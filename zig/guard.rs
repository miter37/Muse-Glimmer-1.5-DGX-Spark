//! Allocation-free Muse DFlash-2 policy. CUDA has already screened the target
//! distribution. This layer can only select a child with an existing KV row.
#![cfg_attr(not(test), no_std)]
use core::{slice, str};

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    terminate()
}

// Pre-built libcore can retain an EH reference on Linux despite panic=abort.
// No unwinding or exceptions are supported across the C ABI.
#[cfg(not(test))]
#[no_mangle]
pub extern "C" fn rust_eh_personality() -> ! {
    terminate()
}

#[cfg(not(test))]
fn terminate() -> ! {
    extern "C" {
        fn abort() -> !;
    }
    unsafe { abort() }
}

const HAN: u32 = 1;
const KO: u32 = 2;
const IDENT: u32 = 3;
const REPLACEMENT: u32 = 4;
const SPACE: u32 = 5;
const TEXT: u32 = 6;
const CODE: u32 = 7;
const SPECIAL: u32 = 200_000;

#[repr(C)]
#[derive(Default, Copy, Clone, Debug)]
pub struct Piece {
    kind: u32,
    len: u32,
    bytes: [u8; 24],
}

// Reverse ByteLevel BPE. A partial scalar may be one perfectly legal half
// of a multi-token character. Never turn that into a replacement character.
fn byte(c: char) -> Option<u8> {
    let n = c as u32;
    match n {
        33..=126 | 161..=172 | 174..=255 => Some(n as u8),
        256..=288 => Some((n - 256) as u8),
        289..=322 => Some((n - 289 + 127) as u8),
        323 => Some(173),
        _ => None,
    }
}

fn classify(bytes: &[u8]) -> Piece {
    let mut p = Piece::default();
    let s = match str::from_utf8(bytes) {
        Ok(v) if !v.is_empty() => v,
        _ => return p,
    };
    let text = s.strip_prefix(' ').unwrap_or(s);
    p.kind = if text == "\u{fffd}" {
        REPLACEMENT
    } else if s == " " {
        SPACE
    } else if text.is_empty()
        || text
            .chars()
            .any(|v| v.is_control() || v.is_whitespace() || v == '\u{fffd}')
    {
        0
    } else if text.chars().all(|c| matches!(c, '一'..='鿿' | '㐀'..='䶿')) {
        HAN
    } else if text.chars().all(|c| matches!(c, '가'..='힣')) {
        KO
    } else if s.len() <= p.bytes.len()
        && text.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && text.bytes().any(|b| b.is_ascii_alphabetic())
    {
        p.len = s.len() as u32;
        p.bytes[..s.len()].copy_from_slice(bytes);
        IDENT
    } else if text.bytes().any(|b| b"(){}[]_=;".contains(&b)) {
        CODE
    } else {
        TEXT
    };
    p
}

/// # Safety
/// The Zig loader supplies a borrowed ByteLevel vocabulary key of length n.
#[no_mangle]
pub unsafe extern "C" fn mg_piece(raw: *const u8, n: usize) -> Piece {
    let mut buf = [0; 128];
    let mut count = 0;
    if let Ok(s) = str::from_utf8(slice::from_raw_parts(raw, n)) {
        for c in s.chars() {
            if let (Some(slot), Some(b)) = (buf.get_mut(count), byte(c)) {
                *slot = b;
                count += 1;
            } else {
                return Piece::default();
            }
        }
    }
    classify(&buf[..count])
}

fn typo(a: Piece, b: Piece) -> bool {
    let a = &a.bytes[..a.len as usize];
    let b = &b.bytes[..b.len as usize];
    if a.len().min(b.len()) < 3 || (a[0] == b' ') != (b[0] == b' ') {
        return false;
    }
    if a.len() == b.len() {
        return a.iter().zip(b).filter(|(x, y)| x != y).count() == 1;
    }
    let (a, b) = if a.len() < b.len() { (a, b) } else { (b, a) };
    let i = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    b.len() == a.len() + 1 && a[i..] == b[i + 1..]
}

#[repr(C)]
#[derive(Default, Copy, Clone, Debug)]
pub struct Row {
    input: u32,
    parent: u32,
    chosen: u32,
    alt: u32,
    confidence: f32,
    odds: f32,
    deficit: f32,
    known: u32,
}

fn reason(r: Row, table: &[Piece], history: &[u32], options: u32) -> u32 {
    let (x, y) = (r.chosen, r.alt);
    if x == y
        || x >= SPECIAL
        || y >= SPECIAL
        || !r.confidence.is_finite()
        || !r.deficit.is_finite()
        || !r.odds.is_finite()
        || !(0.0..=1.0).contains(&r.confidence)
        || (r.known == 0 && r.confidence < 0.95)
    {
        return 0;
    }
    let piece = |t: u32| table.get(t as usize).copied().unwrap_or_default();
    let (a, b) = (piece(x), piece(y));
    if a.kind == 0 || b.kind == 0 || b.kind == REPLACEMENT || b.kind == SPACE {
        return 0;
    }
    if a.kind == REPLACEMENT {
        return 1;
    }
    if options & 1 != 0 && a.kind == HAN && b.kind == KO {
        let mut ko = 0;
        for &t in history.iter().rev().take(16) {
            if t >= SPECIAL {
                break;
            }
            match piece(t).kind {
                HAN => return 0,
                KO => ko += 1,
                _ => {}
            }
        }
        if ko >= 2 {
            return 2;
        }
    }
    if a.kind == IDENT && b.kind == IDENT && typo(a, b) {
        // Require an earlier use of the proposed spelling and no use of
        // the original. Common characters and numbers alone are too weak.
        let code = b.bytes.contains(&b'_')
            || history
                .iter()
                .rev()
                .take(48)
                .any(|&t| piece(t).kind == CODE);
        if code && history.contains(&y) && !history.contains(&x) {
            return 3;
        }
    }
    if options & 2 != 0
        && a.kind == SPACE
        && b.kind == KO
        && history.last().map(|&t| piece(t).kind) == Some(KO)
    {
        return 4;
    }
    if options & 4 != 0 && r.known == 1 && a.kind != SPACE {
        return 5;
    }
    0
}

fn decide(
    rows: &[Row],
    inputs: &[u32],
    parents: Option<&[i32]>,
    draws: &[u32],
    table: &[Piece],
    context: &[u32],
    options: u32,
) -> u32 {
    // The scheduler may trim/reorder a tree or substitute a prompt copy.
    // Require the exact ordered prefix including the pending row and draws.
    for (i, r) in rows.iter().enumerate() {
        let p = parents
            .map(|a| a[i] as u32)
            .unwrap_or((i as u32).wrapping_sub(1));
        if (i == 0 && p != u32::MAX)
            || (i > 0 && p >= i as u32)
            || r.input != inputs[i]
            || r.parent != p
            || r.chosen != draws[i]
        {
            return 0;
        }
    }
    let mut hist = [0; 256 + 64];
    let h = &context[context.len().saturating_sub(256)..];
    hist[..h.len()].copy_from_slice(h);
    let mut n = h.len();
    let mut i = 0;
    loop {
        let r = rows[i];
        if i != 0 || hist[..n].last() != Some(&r.input) {
            hist[n] = r.input;
            n += 1;
        }
        if r.chosen >= SPECIAL {
            return 0;
        }
        let child = |token| {
            (i + 1..rows.len()).find(|&j| rows[j].parent == i as u32 && rows[j].input == token)
        };
        if let Some(j) = child(r.alt) {
            let why = reason(r, table, &hist[..n], options);
            if why != 0 {
                return (why << 16) | (j as u32) << 8 | i as u32;
            }
        }
        match child(r.chosen) {
            Some(next) => i = next,
            None => return 0,
        }
    }
}

/// # Safety
/// Zig owns all slices for this call. The first four have len n (null parents
/// denotes a chain). Context is non-null even when empty. No pointers escape.
#[no_mangle]
pub unsafe extern "C" fn mg_decide(
    rows: *const Row,
    inputs: *const u32,
    parents: *const i32,
    draws: *const u32,
    n: usize,
    table: *const Piece,
    vocab: usize,
    context: *const u32,
    len: usize,
    options: u32,
) -> u32 {
    if !(2..=64).contains(&n) {
        return 0;
    }
    decide(
        slice::from_raw_parts(rows, n),
        slice::from_raw_parts(inputs, n),
        if parents.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(parents, n))
        },
        slice::from_raw_parts(draws, n),
        slice::from_raw_parts(table, vocab),
        slice::from_raw_parts(context, len),
        options,
    )
}

#[cfg(test)]
#[path = "guard_tests.rs"]
mod tests;

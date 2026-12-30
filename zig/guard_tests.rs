use super::*;

fn table() -> Vec<Piece> {
    [
        "날씨가",
        "오늘은",
        "非常",
        "매우",
        "�",
        " ",
        "count",
        "cound",
        "counts",
        "\n",
        "3",
        "한글",
        "식",
        "漢",
        "code",
        "test",
        "(",
    ]
    .iter()
    .map(|t| classify(t.as_bytes()))
    .collect()
}
fn score(x: u32, y: u32) -> Row {
    Row {
        chosen: x,
        alt: y,
        confidence: 0.97,
        odds: 7.,
        known: 1,
        deficit: 0.1,
        ..Row::default()
    }
}
fn check(x: u32, y: u32, context: &[u32], flags: u32) -> u32 {
    reason(score(x, y), &table(), context, flags)
}
#[test]
fn missing_is_not_zero() {
    let mut r = score(4, 3);
    r.known = 0;
    r.confidence = 0.94;
    assert_eq!(reason(r, &table(), &[1, 0], 7), 0);
    r.confidence = 0.98;
    assert_eq!(reason(r, &table(), &[1, 0], 0), 1);
    r.confidence = f32::NAN;
    assert_eq!(reason(r, &table(), &[1, 0], 7), 0);
}
#[test]
fn language_requires_opt_in_and_context() {
    assert_eq!(check(2, 3, &[1, 0], 0), 0);
    assert_eq!(check(2, 3, &[1, 0], 1), 2);
    assert_eq!(check(2, 3, &[1, 0, 13], 1), 0);
    assert_eq!(check(2, 3, &[1, 0, 200007], 1), 0);
    assert_eq!(check(2, 3, &[0], 1), 0);
}
#[test]
fn spaces_and_indentation() {
    assert_eq!(check(5, 3, &[1, 0], 2), 4);
    assert_eq!(check(5, 3, &[1, 0], 0), 0);
    assert_eq!(check(5, 3, &[9], 2), 0);
    assert_eq!(check(9, 3, &[1, 0], 7), 0);
    assert_eq!(check(5, 6, &[1, 0], 7), 0);
}
#[test]
fn code_history() {
    assert_eq!(check(7, 6, &[6], 0), 0);
    assert_eq!(check(7, 6, &[6, 16], 0), 3);
    assert_eq!(check(8, 6, &[6, 16], 0), 3);
    assert_eq!(check(7, 6, &[6, 16, 7], 0), 0);
    assert_eq!(check(7, 6, &[], 0), 0);
    assert_eq!(check(14, 15, &[15], 0), 0);
    assert_eq!(check(10, 6, &[6], 0), 0);
}
#[test]
fn control_and_non_text() {
    assert_eq!(check(200008, 3, &[], 7), 0);
    assert_eq!(check(4, 200008, &[], 7), 0);
    assert_eq!(check(4, 5, &[], 7), 0);
    assert_eq!(check(4, 9, &[], 7), 0);
    assert_eq!(check(4, 3, &[], 0), 1);
}
#[test]
fn gpt_bytelevel() {
    let p = |s: &str| unsafe { mg_piece(s.as_ptr(), s.len()) };
    assert_eq!(p("Ġ").kind, SPACE);
    assert_eq!(p("Ġcount").kind, IDENT);
    assert_eq!(p("ï¿½").kind, REPLACEMENT);
    assert_eq!(p("ï¿").kind, 0);
    assert_eq!(p("ë§¤ìļ°").kind, KO);
    assert_eq!(p("Ċ").kind, 0);
}
fn tree() -> [Row; 5] {
    // Root -> row 1, then from 1 target draws U+FFFD (row 2).
    // Alternative row 4 has its own KV and belongs to 1, not sibling 3.
    [
        Row {
            input: 1,
            parent: u32::MAX,
            ..score(0, 0)
        },
        Row {
            input: 0,
            parent: 0,
            ..score(4, 3)
        },
        Row {
            input: 4,
            parent: 1,
            ..score(6, 6)
        },
        Row {
            input: 3,
            parent: 0,
            ..score(0, 0)
        },
        Row {
            input: 3,
            parent: 1,
            ..score(8, 8)
        },
    ]
}
fn run(r: &[Row]) -> u32 {
    let t = table();
    let i = [1, 0, 4, 3, 3];
    let p = [-1, 0, 1, 0, 1];
    let d = [0, 4, 6, 0, 8];
    let h = [1];
    unsafe {
        mg_decide(
            r.as_ptr(),
            i.as_ptr(),
            p.as_ptr(),
            d.as_ptr(),
            r.len(),
            t.as_ptr(),
            t.len(),
            h.as_ptr(),
            h.len(),
            0,
        )
    }
}
#[test]
fn verified_non_prefix_sibling() {
    assert_eq!(run(&tree()), (1 << 16) | (4 << 8) | 1);
    assert_eq!(run(&tree()[..4]), 0);
}
#[test]
fn stale_and_mismatched() {
    let mut r = tree();
    r[0].input = 2;
    assert_eq!(run(&r), 0);
    let mut r = tree();
    r[4].parent = 0;
    assert_eq!(run(&r), 0);
    let mut r = tree();
    r[1].chosen = 3;
    assert_eq!(run(&r), 0);
}
#[test]
fn unreachable() {
    let mut r = tree();
    r[0].chosen = 3;
    r[0].alt = 3;
    assert_eq!(
        decide(
            &r,
            &[1, 0, 4, 3, 3],
            Some(&[-1, 0, 1, 0, 1]),
            &[3, 4, 6, 0, 8],
            &table(),
            &[],
            0
        ),
        0
    );
}
#[test]
fn greedy_chain() {
    let r = [
        Row {
            input: 1,
            parent: u32::MAX,
            ..score(4, 3)
        },
        Row {
            input: 3,
            parent: 0,
            ..score(6, 6)
        },
    ];
    assert_eq!(
        decide(&r, &[1, 3], None, &[4, 6], &table(), &[1], 0),
        (1 << 16) | (1 << 8)
    );
}
#[test]
fn abi() {
    assert_eq!(core::mem::size_of::<Piece>(), 32);
    assert_eq!(core::mem::size_of::<Row>(), 32);
}

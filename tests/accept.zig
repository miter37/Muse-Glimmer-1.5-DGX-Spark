// Exercise the real Zig readback + Rust decision + TensorFold acceptPath.
// The CUDA output is a synthetic fixture with a non-prefix path.
const std = @import("std");
const Cross = @import("cross").Cross;
const accept = @import("accept");
const Piece = std.meta.Elem(@FieldType(Cross, "pieces"));
const Row = std.meta.Elem(@FieldType(Cross, "rows"));
extern fn mg_piece([*]const u8, usize) Piece;
const Stream = struct {
    guard: struct { windows: u64 = 0, hits: u64 = 0, thinking_hits: u64 = 0 } = .{},
    think_open: bool = true,
    context: struct { items: []const u32 } = .{ .items = &.{1} },
    think_end: i64 = -1,
    eos: u32 = 200008,
    pub fn isEos(s: *const Stream, t: u32) bool {
        return t == s.eos;
    }
};
const Lane = struct {
    rows: struct { items: []const u32 },
    guard_active: bool = true,
    guard_child: u32 = 0,
    slot: usize = 0,
};
const Lanes = struct {
    lane: Lane,
    pub fn getPtr(l: *Lanes, _: *Stream) ?*Lane {
        return &l.lane;
    }
};
const Window = struct { stream: *Stream, parents: ?[]const i32, positions: []const u64 };

test "Rust FFI to TensorFold acceptance switches only to the verified child" {
    const ids = [_]u32{ 1, 0, 4, 3, 3 };
    const par = [_]i32{ -1, 0, 1, 0, 1 };
    const initial = [_]u32{ 0, 4, 6, 0, 8 };
    var results: [5]Row = undefined;
    for (&results, 0..) |*r, i| r.* = .{ .input = ids[i], .parent = @bitCast(par[i]), .chosen = initial[i], .alt = if (i == 1) 3 else initial[i], .confidence = 0.98, .odds = 8, .deficit = 0.1, .known = 1 };
    var table: [9]Piece = @splat(std.mem.zeroes(Piece));
    table[3] = mg_piece("ë§¤ìļ°", "ë§¤ìļ°".len);
    table[4] = mg_piece("ï¿½", "ï¿½".len);
    var cross: Cross = .{ .pieces = &table, .store = .{ .ptr = @intFromPtr(&results) }, .mode = .shadow, .offset = 0, .options = 0, .p = 0.9, .odds = 5, .gap = 0.5, .trace = false };
    var s = Stream{};
    var b = struct { lanes: Lanes }{ .lanes = .{ .lane = .{ .rows = .{ .items = &ids } } } };
    const w = [_]Window{.{ .stream = &s, .parents = &par, .positions = &.{ 42, 43, 44, 43, 44 } }};
    var got = initial;
    try cross.finish(&b, &w, &got);
    try std.testing.expectEqualSlices(u32, &initial, &got);
    try std.testing.expectEqual(1, s.guard.hits);
    try std.testing.expectEqual(1, s.guard.thinking_hits);
    cross.mode = .apply;
    s.eos = 4;
    try cross.finish(&b, &w, &got);
    try std.testing.expectEqualSlices(u32, &initial, &got);
    s.eos = 200008;
    try cross.finish(&b, &w, &got);
    try std.testing.expectEqualSlices(u32, &.{ 0, 3, 6, 0, 8 }, &got);
    try std.testing.expectEqual(4, b.lanes.lane.guard_child);
    const path = try accept.acceptPath(std.testing.allocator, &ids, &par, &got);
    defer std.testing.allocator.free(path);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 4 }, path);
}

test "load optional real ByteLevel vocabulary" {
    if (std.c.getenv("TF_MG_GUARD_TOKENIZER") == null) return error.SkipZigTest;
    var c = (try Cross.init(std.testing.allocator, std.testing.io, &.{}, 202048, 128)).?;
    defer c.deinit(std.testing.allocator);
    var freq: [8]usize = @splat(0);
    for (c.pieces) |p| freq[p.kind] += 1;
    try std.testing.expect(freq[1] > 0 and freq[2] > 0 and freq[3] > 0 and freq[4] > 0 and freq[5] == 1);
}

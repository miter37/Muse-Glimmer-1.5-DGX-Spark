// Host-only replacement for one D2H copy. No inference is performed.
const std = @import("std");
pub const Driver = struct {};
pub const DeviceBuffer = struct {
    ptr: u64,
    pub fn download(b: DeviceBuffer, offset: usize, bytes: []u8) !void {
        const src: [*]const u8 = @ptrFromInt(b.ptr + offset);
        @memcpy(bytes, src[0..bytes.len]);
    }
    pub fn alloc(_: *const Driver, _: usize) !DeviceBuffer {
        return .{ .ptr = 0 };
    }
    pub fn free(_: *DeviceBuffer) void {}
};

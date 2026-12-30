// Exercise the retry paths without relying on an intermittent driver error.
// The picture tests cover real Metal. Here only the disk operations are real.
#import "gpu_archive.m"
#include <assert.h>

@interface TestArchive : NSObject
@property BOOL failWrite;
@end
@implementation TestArchive
- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error {
    BOOL written = [@"candidate" writeToURL:url atomically:NO encoding:NSUTF8StringEncoding error:error];
    return written && !self.failWrite;
}
@end

@interface TestDevice : NSObject
@end
@implementation TestDevice
- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)d error:(NSError **)error {
    if (d.url && ![NSData dataWithContentsOfURL:d.url options:0 error:error]) return nil;
    return (id<MTLBinaryArchive>)[TestArchive new];
}
@end

enum Fault { BUILD, WRITE, VERIFY, REOPEN, ALWAYS };

static void check(enum Fault fault) {
    id<MTLDevice> device = (id<MTLDevice>)[TestDevice new];
    NSURL *url = [NSURL fileURLWithPath:@"test.metalarc"];
    NSFileManager *fm = NSFileManager.defaultManager;
    __block int builds = 0, reads = 0;
    Populate add = ^BOOL(id<MTLBinaryArchive> archive, NSError **err) {
        ++builds;
        ((TestArchive *)archive).failWrite = fault == WRITE && builds == 1;
        return !(fault == BUILD && builds == 1);
    };
    Lookup use = ^id(id<MTLBinaryArchive> archive, NSError **err) {
        ++reads;
        if (fault == ALWAYS || (fault == VERIFY && reads == 1) || (fault == REOPEN && reads == 2)) return nil;
        return archive;
    };
    id state = cached(device, url, @"gather", add, use);
    if (fault == ALWAYS) {
        assert(!state && ![fm fileExistsAtPath:url.path] && builds == 2 && reads == 2);
    } else {
        assert(state && [fm fileExistsAtPath:url.path]);
        assert(cached(device, url, @"gather", add, use));
        assert(builds == (fault == REOPEN ? 1 : 2));
        assert(reads == (fault == BUILD || fault == WRITE ? 2 : 3));
        assert([fm removeItemAtURL:url error:nil]);
    }
    assert([fm contentsOfDirectoryAtPath:@"." error:nil].count == 0);
}

int main(void) {
    @autoreleasepool {
        check(BUILD);
        check(WRITE);
        check(VERIFY);
        check(REOPEN);
        check(ALWAYS);
    }
}

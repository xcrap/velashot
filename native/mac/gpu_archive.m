// Rebuildable Metal binaries for use by a later invocation. All callers
// can create the same pipeline directly when the filesystem is unavailable.
#import "mac.h"
#import <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>

static NSString *digest(NSString *s) {
    NSData *data = [s dataUsingEncoding:NSUTF8StringEncoding];
    if (!data || data.length > UINT32_MAX) return nil;
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes, (CC_LONG)data.length, hash);
    char hex[2 * sizeof hash + 1];
    const char *digits = "0123456789abcdef";
    for (size_t i = 0; i < sizeof hash; i++) {
        hex[2 * i] = digits[hash[i] >> 4];
        hex[2 * i + 1] = digits[hash[i] & 15];
    }
    hex[sizeof hex - 1] = 0;
    return @(hex);
}

// Avoid hashing a large shader once per entry point.
NSString *mac_archive_source(NSString *source) {
    if (getenv("VELASHOT_NO_CACHE") || getenv("BLOODSHOT_NO_CACHE")) return nil;
    return digest(source);
}

static NSURL *archive_path(id<MTLDevice> device, NSString *sourceKey, NSString *entry) {
    if (!sourceKey) return nil;
    static NSURL *folder;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSFileManager *fm = NSFileManager.defaultManager;
        const char *root = getenv("VELASHOT_METAL_CACHE");
        NSURL *base = root && *root ? [NSURL fileURLWithPath:@(root) isDirectory:YES]
            : [fm URLsForDirectory:NSCachesDirectory inDomains:NSUserDomainMask].firstObject;
        NSURL *dir = [base URLByAppendingPathComponent:@"velashot/metal-v1" isDirectory:YES];
        if (!dir || ![fm createDirectoryAtURL:dir withIntermediateDirectories:YES
                                   attributes:@{NSFilePosixPermissions:@0700} error:nil]) return;
        struct stat st;
        if (!lstat(dir.fileSystemRepresentation, &st) && S_ISDIR(st.st_mode) &&
            st.st_uid == geteuid() && !(st.st_mode & 0022)) folder = dir;
    });
    if (!folder) return nil;
    NSString *key = digest([NSString stringWithFormat:@"%llu/%@/%@/%@",
        (unsigned long long)device.registryID, NSProcessInfo.processInfo.operatingSystemVersionString, sourceKey, entry]);
    return key ? [folder URLByAppendingPathComponent:[key stringByAppendingString:@".metalarc"]] : nil;
}

static void diagnose(NSString *key, const char *step, NSError *error) {
    if (getenv("VELASHOT_ARCHIVE_LOG"))
        fprintf(stderr, "Metal archive %s for %s: %s\n", step, key.UTF8String, mac_reason(error).UTF8String);
}

// An archive can open successfully without containing the requested pipeline.
// Only a strict lookup against the bytes read from disk counts as a hit.
typedef id (^Lookup)(id<MTLBinaryArchive>, NSError **);
typedef BOOL (^Populate)(id<MTLBinaryArchive>, NSError **);

static id lookup(id<MTLDevice> device, NSURL *url, NSString *key, Lookup use, int attempts) {
    struct stat st;
    if (lstat(url.fileSystemRepresentation, &st)) {
        if (errno != ENOENT) diagnose(key, "stat failed", [NSError errorWithDomain:NSPOSIXErrorDomain code:errno userInfo:nil]);
        return nil;
    }
    if (!S_ISREG(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 0022) ||
        st.st_size <= 0 || st.st_size > (64 << 20)) {
        if (getenv("VELASHOT_ARCHIVE_LOG")) fprintf(stderr, "Metal archive invalid file for %s\n", key.UTF8String);
        return nil;
    }
    MTLBinaryArchiveDescriptor *d = [MTLBinaryArchiveDescriptor new];
    d.url = url;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        NSError *error = nil;
        id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:d error:&error];
        id state = archive ? use(archive, &error) : nil;
        if (state) return state;
        diagnose(key, archive ? "pipeline rejected" : "open failed", error);
    }
    return nil;
}

static id cached(id<MTLDevice> device, NSURL *url, NSString *key, Populate add, Lookup use) {
    if (!url) return nil;
    // Reopen once if Metal rejects an existing entry. Never count a pipeline
    // created by ordinary compilation as an archive hit.
    id found = lookup(device, url, key, use, 2);
    if (found) {
        if (getenv("VELASHOT_ARCHIVE_LOG")) fprintf(stderr, "Metal archive hit %s\n", key.UTF8String);
        return found;
    }
    if (getenv("VELASHOT_ARCHIVE_LOG")) fprintf(stderr, "Metal archive miss %s\n", key.UTF8String);
    // Populate before creating the pipeline. Round-trip a candidate through
    // Metal before publishing it. A failed write or incomplete binary gets
    // one fresh attempt, then the caller can still compile without the cache.
    for (int attempt = 0; attempt < 2; ++attempt) {
        NSError *error = nil;
        id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&error];
        if (!archive || !add(archive, &error)) {
            diagnose(key, "build failed", error);
            continue;
        }
        NSURL *temp = [url.URLByDeletingLastPathComponent URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
        if (![archive serializeToURL:temp error:&error]) {
            diagnose(key, "write failed", error);
        } else {
            id state = lookup(device, temp, key, use, 1);
            if (state) {
                if (rename(temp.fileSystemRepresentation, url.fileSystemRepresentation) == 0) return state;
                diagnose(key, "publish failed", [NSError errorWithDomain:NSPOSIXErrorDomain code:errno userInfo:nil]);
            }
        }
        unlink(temp.fileSystemRepresentation);
    }
    return nil;
}

id<MTLComputePipelineState> mac_compute_state(NSString *sourceKey, NSString *key,
                                            MTLComputePipelineDescriptor *shape, NSError **error) {
    id<MTLDevice> device = shape.computeFunction.device;
    NSURL *url = archive_path(device, sourceKey, [@"compute/" stringByAppendingString:key]);
    id<MTLComputePipelineState> state = cached(device, url, key, ^BOOL(id<MTLBinaryArchive> archive, NSError **err) {
        return [archive addComputePipelineFunctionsWithDescriptor:shape error:err];
    }, ^id(id<MTLBinaryArchive> archive, NSError **err) {
        shape.binaryArchives = @[archive];
        id found = [device newComputePipelineStateWithDescriptor:shape
            options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:err];
        shape.binaryArchives = @[];
        return found;
    });
    return state ?: [device newComputePipelineStateWithDescriptor:shape options:0 reflection:nil error:error];
}

id<MTLRenderPipelineState> mac_sprite_state(NSString *source, MTLRenderPipelineDescriptor *shape, NSError **error) {
    id<MTLDevice> device = shape.vertexFunction.device;
    NSString *key = [NSString stringWithFormat:@"sprite/%@/%@/%lu", shape.vertexFunction.name,
        shape.fragmentFunction.name, (unsigned long)shape.colorAttachments[0].pixelFormat];
    NSURL *url = archive_path(device, mac_archive_source(source), key);
    id<MTLRenderPipelineState> state = cached(device, url, key, ^BOOL(id<MTLBinaryArchive> archive, NSError **err) {
        return [archive addRenderPipelineFunctionsWithDescriptor:shape error:err];
    }, ^id(id<MTLBinaryArchive> archive, NSError **err) {
        shape.binaryArchives = @[archive];
        id found = [device newRenderPipelineStateWithDescriptor:shape
            options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:err];
        shape.binaryArchives = @[];
        return found;
    });
    return state ?: [device newRenderPipelineStateWithDescriptor:shape error:error];
}

// Rebuildable Metal binaries for use by a later invocation. All callers
// can create the same pipeline directly when the filesystem is unavailable.
#import "mac.h"
#import <CommonCrypto/CommonDigest.h>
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

static id<MTLBinaryArchive> existing(id<MTLDevice> device, NSURL *url) {
    struct stat st;
    if (!url || lstat(url.fileSystemRepresentation, &st) || !S_ISREG(st.st_mode) ||
        st.st_uid != geteuid() || (st.st_mode & 0022) || st.st_size <= 0 || st.st_size > (64 << 20)) return nil;
    MTLBinaryArchiveDescriptor *d = [MTLBinaryArchiveDescriptor new];
    d.url = url;
    return [device newBinaryArchiveWithDescriptor:d error:nil];
}

static void save(id<MTLBinaryArchive> archive, NSURL *url) {
    // Writers never expose partial data to another process using this key.
    NSURL *tmp = [url.URLByDeletingLastPathComponent URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
    if (![archive serializeToURL:tmp error:nil] ||
        rename(tmp.fileSystemRepresentation, url.fileSystemRepresentation)) unlink(tmp.fileSystemRepresentation);
}

static void report(NSString *name, bool hit) {
    if (getenv("VELASHOT_ARCHIVE_LOG"))
        fprintf(stderr, "Metal archive %s %s\n", hit ? "hit" : "miss", name.UTF8String);
}

id<MTLComputePipelineState> mac_compute_state(NSString *sourceKey, NSString *key,
                                            MTLComputePipelineDescriptor *shape, NSError **error) {
    id<MTLDevice> device = shape.computeFunction.device;
    NSURL *url = archive_path(device, sourceKey, [@"compute/" stringByAppendingString:key]);
    id<MTLBinaryArchive> archive = existing(device, url);
    if (archive) {
        shape.binaryArchives = @[archive];
        id<MTLComputePipelineState> found = [device newComputePipelineStateWithDescriptor:shape
            options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
        shape.binaryArchives = @[];
        if (found) {
            report(key, true);
            return found;
        }
    }
    id<MTLComputePipelineState> made = [device newComputePipelineStateWithDescriptor:shape
        options:0 reflection:nil error:error];
    if (url && made) {
        report(key, false);
        archive = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:nil];
        if ([archive addComputePipelineFunctionsWithDescriptor:shape error:nil]) save(archive, url);
    }
    return made;
}

id<MTLRenderPipelineState> mac_sprite_state(NSString *source, MTLRenderPipelineDescriptor *shape, NSError **error) {
    id<MTLDevice> device = shape.vertexFunction.device;
    NSString *key = [NSString stringWithFormat:@"sprite/%@/%@/%lu", shape.vertexFunction.name,
        shape.fragmentFunction.name, (unsigned long)shape.colorAttachments[0].pixelFormat];
    NSURL *url = archive_path(device, mac_archive_source(source), key);
    id<MTLBinaryArchive> archive = existing(device, url);
    if (archive) {
        shape.binaryArchives = @[archive];
        id<MTLRenderPipelineState> found = [device newRenderPipelineStateWithDescriptor:shape
            options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
        shape.binaryArchives = @[];
        if (found) {
            report(key, true);
            return found;
        }
    }
    id<MTLRenderPipelineState> made = [device newRenderPipelineStateWithDescriptor:shape error:error];
    if (url && made) {
        report(key, false);
        archive = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:nil];
        if ([archive addRenderPipelineFunctionsWithDescriptor:shape error:nil]) save(archive, url);
    }
    return made;
}

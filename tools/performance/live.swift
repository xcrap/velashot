// macOS Vision and AVFoundation adapter for performance live. Camera and movie
// frames go through the same pose detector. Only landmarks cross into Vela.
import AppKit
import AVFoundation
import Vision

private struct CaptureError: LocalizedError {
    var errorDescription: String?
    init(_ text: String) { errorDescription = text }
}

private struct Recording: Encodable {
    let version = 1
    let size: [Int]
    let fps: Int
    let metadata: [String: String]
    let frames: [[[Double]]?]
}

private typealias Pose = [[Double]]
private typealias Joint = VNHumanBodyPose3DObservation.JointName
private let joints: [(Int, Joint)] = [
    (0, .centerHead), (11, .leftShoulder), (12, .rightShoulder), (13, .leftElbow),
    (14, .rightElbow), (15, .leftWrist), (16, .rightWrist), (23, .leftHip),
    (24, .rightHip), (25, .leftKnee), (26, .rightKnee), (27, .leftAnkle), (28, .rightAnkle)
]

private final class Recorder {
    let fps: Int
    let limit: Int
    var samples = [Pose?]()
    var size = [Int]()
    var first: Double?
    private let detector = VNDetectHumanBodyPose3DRequest()

    init(seconds: Double, fps: Int) {
        self.fps = fps
        self.limit = Int((seconds * Double(fps)).rounded())
    }

    // Vision's camera origin matrix rotates the actor's hip-local coordinates
    // into the camera axes. Omit translation to keep the hip as the 3D origin.
    // The Vela observation plane starts at top left, with +Y up, +Z near in 3D.
    func observe(_ handler: VNImageRequestHandler, width: Int, height: Int) throws -> Pose? {
        try handler.perform([detector])
        guard let person = detector.results?.first else { return nil }
        func rotate(_ p: SIMD4<Float>) -> SIMD4<Float> {
            person.cameraOriginMatrix * SIMD4(p.x,p.y,p.z,0)
        }
        var pose = Pose(repeating: [0,0,0,0,0,0], count: 33)
        for (index, joint) in joints {
            let image = try person.pointInImage(joint)
            let xyz = try rotate(person.recognizedPoint(joint).position.columns.3)
            pose[index] = [image.x * Double(width), (1 - image.y) * Double(height),
                           Double(xyz.x), Double(xyz.y), Double(xyz.z), 1]
        }
        // Vision's body rig ends at the ankles and has a single head center.
        // Use the rest boot's toe displacement with low trust, never a measured toe.
        pose[7] = pose[0]
        pose[8] = pose[0]
        let toeOffset = rotate(SIMD4(0,-0.068,0.132,0))
        for side in 0...1 {
            var toe = pose[27+side]
            let scale = hypot(pose[11+side][0]-pose[23+side][0], pose[11+side][1]-pose[23+side][1]) / 0.446
            toe[0] += scale * Double(toeOffset.x)
            toe[1] -= scale * Double(toeOffset.y)
            for axis in 0...2 { toe[2+axis] += Double(toeOffset[axis]) }
            toe[5] = 0.2
            pose[31+side] = toe
        }
        return pose
    }

    // Camera processing may fall behind the requested clock. Interpolate only
    // short timestamp gaps between valid poses. Keep failed detections as null.
    func record(_ handler: VNImageRequestHandler, at time: Double, width: Int, height: Int) throws -> Pose? {
        guard time.isFinite else { throw CaptureError("Invalid camera timestamp") }
        let elapsed = max(0, time - (first ?? time))
        let frame = Int(min(Double(limit), (elapsed * Double(fps)).rounded()))
        if frame < samples.count { return samples.last ?? nil }
        let pose = try observe(handler, width: width, height: height)
        if first == nil {
            if pose == nil { return nil }
            first = time
            size = [width, height]
        }
        guard size == [width, height] else { throw CaptureError("Source dimensions changed") }
        let gap = frame - samples.count
        if gap > 0, gap <= fps/2, let current = pose, let previous = samples.last ?? nil {
            for j in 1...gap {
                let t = Double(j) / Double(gap + 1)
                samples.append(zip(previous, current).map { a, b in
                    zip(a,b).map { x,y in x + t * (y-x) }
                })
            }
        }
        while samples.count < frame { samples.append(nil) }
        if samples.count < limit { samples.append(pose) }
        return pose
    }

    func finish() throws {
        guard samples.count >= (fps + 3) / 4 + 1 else {
            throw CaptureError("No complete pose recorded. Keep one person visible from head to foot for at least half a second.")
        }
        let data = Recording(size: size, fps: fps, metadata: ["tracker":"apple-vision-3d",
            "feet":"estimated from ankles", "units":"m"], frames: samples)
        FileHandle.standardOutput.write(try JSONEncoder().encode(data))
    }

    func movie(_ url: URL) async throws {
        let asset = AVURLAsset(url: url)
        let duration = try await asset.load(.duration).seconds
        guard duration.isFinite, duration > 0 else { throw CaptureError("Invalid movie duration") }
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 1280, height: 1280)
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero
        for i in 0..<limit {
            let time = CMTime(value: Int64(i), timescale: CMTimeScale(fps))
            if time.seconds >= duration { break }
            let image = try await generator.image(at: time).image
            try autoreleasepool {
                _ = try record(VNImageRequestHandler(cgImage: image), at: time.seconds,
                               width: image.width, height: image.height)
            }
        }
        try finish()
    }
}

// One serial queue for camera sample processing and recording state. The live
// layer is a preview only. Closing the window or pressing Escape cancels the take.
private final class Camera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, NSWindowDelegate {
    let take: Recorder
    let session = AVCaptureSession()
    let queue = DispatchQueue(label: "pt.velashot.pose", qos: .userInitiated)
    let preview = AVCaptureVideoPreviewLayer()
    let overlay = CAShapeLayer()
    var window: NSWindow?
    var done = false
    init(_ recording: Recorder) { take = recording }
    func windowWillClose(_ notification: Notification) { stop("Capture cancelled") }
    func stop(_ message: String?) {
        guard !done else { return }
        done = true
        queue.async {
            self.session.stopRunning()
            if let message { fail(message) }
            do { try self.take.finish() } catch { fail(error.localizedDescription) }
            exit(0)
        }
    }

    func start(_ index: Int) throws {
        let devices = AVCaptureDevice.DiscoverySession(deviceTypes: [.builtInWideAngleCamera, .external, .continuityCamera],
                                                      mediaType: .video, position: .unspecified).devices
        guard devices.indices.contains(index) else { throw CaptureError("No camera at index \(index)") }
        let input = try AVCaptureDeviceInput(device: devices[index])
        let output = AVCaptureVideoDataOutput()
        if session.canSetSessionPreset(.hd1280x720) { session.sessionPreset = .hd1280x720 }
        guard session.canAddInput(input) else { throw CaptureError("Cannot open this camera") }
        session.addInput(input)
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else { throw CaptureError("Cannot access camera frames") }
        session.addOutput(output)
        let rect = NSRect(x: 0, y: 0, width: 864, height: 486)
        let view = NSWindow(contentRect: rect, styleMask: [.titled,.closable], backing: .buffered, defer: false)
        view.isReleasedWhenClosed = false
        view.title = "Velashot  •  Step into frame to record"
        view.delegate = self
        view.contentView?.wantsLayer = true
        preview.session = session
        preview.videoGravity = .resizeAspect
        preview.frame = rect
        view.contentView?.layer?.addSublayer(preview)
        overlay.frame = rect
        overlay.strokeColor = NSColor.systemMint.cgColor
        overlay.lineWidth = 4
        overlay.lineCap = .round
        overlay.fillColor = nil
        preview.addSublayer(overlay)
        view.center()
        view.makeKeyAndOrderFront(nil)
        window = view
        NSApp.activate()
        NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            if event.keyCode == 53 { self.stop("Capture cancelled") }
            if event.keyCode == 49 { self.stop(nil) }
            return nil
        }
        queue.async { self.session.startRunning() }
        DispatchQueue.main.asyncAfter(deadline: .now()+30+Double(take.limit)/Double(take.fps)) {
            self.stop("Capture timed out. Check that the camera can see the full body.")
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let frame = sample.imageBuffer, take.samples.count < take.limit else { return }
        let width = CVPixelBufferGetWidth(frame), height = CVPixelBufferGetHeight(frame)
        do {
            let pose = try take.record(VNImageRequestHandler(cvPixelBuffer: frame), at: sample.presentationTimeStamp.seconds,
                                       width: width, height: height)
            let count = take.samples.count
            DispatchQueue.main.async {
                let path = CGMutablePath()
                if let p = pose {
                    for chain in [[11,12,24,23,11], [11,13,15], [12,14,16], [23,25,27], [24,26,28], [0,11]] {
                        for i in chain.indices {
                            let point = p[chain[i]]
                            let normalized = CGPoint(x:point[0]/Double(width), y:point[1]/Double(height))
                            let screen = self.preview.layerPointConverted(fromCaptureDevicePoint: normalized)
                            if i == 0 { path.move(to: screen) } else { path.addLine(to: screen) }
                        }
                    }
                }
                self.overlay.path = path
                if count > 0 {
                    self.window?.title = "Velashot  •  \(count) / \(self.take.limit) frames  •  Space to finish, Esc to cancel"
                }
                if count >= self.take.limit { self.stop(nil) }
            }
        } catch {
            DispatchQueue.main.async { self.stop(error.localizedDescription) }
        }
    }
}

private func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

@main
struct Capture {
    @MainActor static func main() {
        let args = CommandLine.arguments
        guard args.count == 5, let seconds = Double(args[1]), (0.5...120).contains(seconds),
              let fps = Int(args[2]), (10...60).contains(fps), let index = Int(args[3]), index >= 0 else {
            fail("Expected seconds, frame rate, camera index and movie path or -")
        }
        let recorder = Recorder(seconds: seconds, fps: fps)
        if args[4] != "-" {
            Task.detached {
                do {
                    try await recorder.movie(URL(fileURLWithPath: args[4]))
                    exit(0)
                } catch { fail(error.localizedDescription) }
            }
            dispatchMain()
        }
        // Enter the AppKit event loop once, outside any main-queue callback.
        // Capture and permission callbacks can then dispatch UI updates freely.
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let camera = Camera(recorder)
        AVCaptureDevice.requestAccess(for: .video) { granted in
            guard granted else { fail("Camera permission denied") }
            DispatchQueue.main.async {
                do { try camera.start(index) } catch { fail(error.localizedDescription) }
            }
        }
        app.run()
    }
}

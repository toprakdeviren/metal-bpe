/*
 * Engine.swift
 *
 * Process-wide Metal device, command queue, runtime MSL 4.0 shader library,
 * cached compute pipelines, and shared-memory buffer allocation.
 *
 *   SETUP      default device, command queue, and manifest-ordered `.metal` compilation
 *   PIPELINES  compute pipeline lookup and caching by kernel name
 *   BUFFERS    command buffers and shared-storage `MTLBuffer` allocation
 */

import Foundation
import Metal


final class Engine: @unchecked Sendable {
    static let shaderManifest = [
        "Core/Common",
        "Codec/Encoding",
        "Codec/Decoding",
        "Training/PairTable",
        "Training/PairLists",
        "Training/TableBuild",
        "Training/MergeZero",
        "Training/SequentialMerge",
        "Training/Wavefront/WavefrontTypes",
        "Training/Wavefront/WavefrontTopK",
        "Training/Wavefront/WavefrontInspect",
        "Training/Wavefront/WavefrontCertify",
        "Training/Wavefront/WavefrontApply",
        "WordCounting/WordCounter",
        "Training/LongWord/LongWordBuild",
        "Training/LongWord/LongWordCommon",
        "Training/LongWord/LongWordSequential",
        "Training/LongWord/LongWordWavefrontInspect",
        "Training/LongWord/LongWordWavefrontApply"
    ]

    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let uses64BitAtomics: Bool
    private let library: MTLLibrary

    private let pipelineLock = NSLock()
    private var pipelines: [String: MTLComputePipelineState] = [:]

    private static let sharedLock = NSLock()
    nonisolated(unsafe) private static var cached: Engine?


    /* ============================================================
     * SETUP
     * ============================================================ */

    static func shared() throws -> Engine {
        sharedLock.lock()
        defer { sharedLock.unlock() }

        if let existing = cached {
            return existing
        }

        let instance = try Engine()
        cached = instance
        return instance
    }


    /*
     * Recursively validates that `Shaders/**/*.metal` matches `manifest` 1-to-1 by relative path,
     * then concatenates the sources strictly in `manifest` order as one translation unit.
     */
    static func combinedShaderSource(
        in shadersRoot: URL? = nil,
        manifest: [String] = shaderManifest
    ) throws -> String {
        var seenManifest = Set<String>()
        seenManifest.reserveCapacity(manifest.count)

        for entry in manifest {
            if !seenManifest.insert(entry).inserted {
                throw MetalBPEError.shaderUnavailable("duplicate shader manifest entry: \(entry)")
            }
        }

        guard let rawRoot = shadersRoot ?? Bundle.module.url(forResource: "Shaders", withExtension: nil) else {
            throw MetalBPEError.shaderUnavailable("missing Shaders resource directory")
        }

        let rootURL = rawRoot.resolvingSymlinksInPath().standardizedFileURL
        let rootPrefix = rootURL.path.hasSuffix("/") ? rootURL.path : rootURL.path + "/"

        guard let enumerator = FileManager.default.enumerator(
            at: rootURL,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            throw MetalBPEError.shaderUnavailable("unable to enumerate Shaders directory at \(rootURL.path)")
        }

        var byRelativePath: [String: URL] = [:]
        byRelativePath.reserveCapacity(manifest.count)

        for case let fileURL as URL in enumerator {
            guard fileURL.pathExtension == "metal" else {
                continue
            }

            let values = try fileURL.resourceValues(forKeys: [.isRegularFileKey])
            guard values.isRegularFile == true else {
                continue
            }

            let standardized = fileURL.resolvingSymlinksInPath().standardizedFileURL
            guard standardized.path.hasPrefix(rootPrefix) else {
                continue
            }

            let relativeWithExt = String(standardized.path.dropFirst(rootPrefix.count))
            let relativeKey = String(relativeWithExt.dropLast(".metal".count))
            byRelativePath[relativeKey] = standardized
        }

        for entry in manifest {
            if byRelativePath[entry] == nil {
                throw MetalBPEError.shaderUnavailable("missing shader Shaders/\(entry).metal")
            }
        }

        let unexpected = byRelativePath.keys.filter { !seenManifest.contains($0) }.sorted()

        if !unexpected.isEmpty {
            let extraList = unexpected.joined(separator: ", ")
            throw MetalBPEError.shaderUnavailable(
                "unexpected Shaders/**/*.metal files not in manifest: [\(extraList)]"
            )
        }

        var sources: [String] = []
        sources.reserveCapacity(manifest.count)

        for entry in manifest {
            sources.append(try String(contentsOf: byRelativePath[entry]!, encoding: .utf8))
        }

        return sources.joined(separator: "\n")
    }


    init(device: MTLDevice? = nil, use64BitAtomics: Bool? = nil) throws {
        guard let metalDevice = device ?? MTLCreateSystemDefaultDevice() else {
            throw MetalBPEError.noMetalDevice
        }

        guard let queue = metalDevice.makeCommandQueue() else {
            throw MetalBPEError.gpuUnavailable("command queue")
        }

        let combinedSource = try Self.combinedShaderSource()
        let supports64BitMax = use64BitAtomics ?? metalDevice.supportsFamily(.apple8)
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        options.preprocessorMacros = [
            "BPE_DIRTY_WORDS": NSNumber(value: ShaderConfig.dirtyWords),
            "BPE_HAVE_ATOMIC_ULONG": NSNumber(value: supports64BitMax ? 1 : 0)
        ]

        do {
            self.library = try metalDevice.makeLibrary(source: combinedSource, options: options)
        } catch {
            throw MetalBPEError.shaderUnavailable("\(error)")
        }

        self.device = metalDevice
        self.commandQueue = queue
        self.uses64BitAtomics = supports64BitMax
    }


    /* ============================================================
     * PIPELINES
     * ============================================================ */

    /* Cached compute pipeline for kernel `name`, compiled on first request. */
    func pipeline(_ name: String) throws -> MTLComputePipelineState {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }

        if let existing = pipelines[name] {
            return existing
        }

        guard let function = library.makeFunction(name: name) else {
            throw MetalBPEError.shaderUnavailable("kernel \(name) not found")
        }

        do {
            let compiled = try device.makeComputePipelineState(function: function)
            pipelines[name] = compiled
            return compiled
        } catch {
            throw MetalBPEError.shaderUnavailable("kernel \(name): \(error)")
        }
    }


    /* ============================================================
     * BUFFERS
     * ============================================================ */

    func makeCommandBuffer() throws -> MTLCommandBuffer {
        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            throw MetalBPEError.gpuUnavailable("command buffer")
        }

        return commandBuffer
    }


    func makeBuffer(length: Int) throws -> MTLBuffer {
        let exceedsLimit = length < 0 || length > device.maxBufferLength

        if exceedsLimit {
            throw MetalBPEError.gpuUnavailable("MTLBuffer (\(length) bytes)")
        }

        let byteLength = max(length, 16)
        guard let buffer = device.makeBuffer(length: byteLength, options: .storageModeShared) else {
            throw MetalBPEError.gpuUnavailable("MTLBuffer (\(byteLength) bytes)")
        }

        return buffer
    }


    func makeBuffer<Element>(bytes: [Element]) throws -> MTLBuffer {
        let actualBytes = bytes.count * MemoryLayout<Element>.stride
        let buffer = try makeBuffer(length: actualBytes)

        if actualBytes > 0 {
            bytes.withUnsafeBytes { rawBytes in
                if let base = rawBytes.baseAddress {
                    buffer.contents().copyMemory(from: base, byteCount: actualBytes)
                }
            }
        }

        return buffer
    }
}

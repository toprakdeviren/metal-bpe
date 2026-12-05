/*
 * CommandUtilities.swift
 *
 * Shared 1D compute dispatch geometry and command-buffer encoder/status helpers.
 */

import Metal


enum GPUDispatch {
    static let threadgroup256 = MTLSize(width: 256, height: 1, depth: 1)
    static let singleGroup = MTLSize(width: 1, height: 1, depth: 1)


    static func grid1D(_ width: Int) -> MTLSize {
        return MTLSize(width: width, height: 1, depth: 1)
    }


    static func roundedGrid(_ threadCount: Int) -> MTLSize {
        let alignedWidth = max(256, (threadCount + 255) / 256 * 256)
        return MTLSize(width: alignedWidth, height: 1, depth: 1)
    }
}


extension MTLCommandBuffer {
    func makeComputeEncoder() throws -> MTLComputeCommandEncoder {
        guard let encoder = makeComputeCommandEncoder() else {
            throw MetalBPEError.gpuUnavailable("compute command encoder")
        }

        return encoder
    }


    func checkStatus(context: String) throws {
        if status == .error {
            let detail = error.map { "\($0)" } ?? "error"
            throw MetalBPEError.gpuUnavailable("\(context) command buffer: \(detail)")
        }
    }
}

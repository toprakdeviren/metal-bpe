// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "metal-bpe",
    platforms: [
        // Requires Metal 4 (MSL 4.0).
        .macOS("26.0")
    ],
    products: [
        .library(name: "MetalBPE", targets: ["MetalBPE"]),
    ],
    targets: [
        .target(
            name: "MetalBPE",
            // Keep `.copy` so the raw `Shaders/**/*.metal` sources are bundled for
            // runtime MSL 4.0 compilation in `GPU/Core/Engine.swift` (using `.process`
            // precompiles them into `default.metallib` and omits the source tree).
            resources: [.copy("Shaders")]
        ),
        .testTarget(
            name: "MetalBPETests",
            dependencies: ["MetalBPE"]
        ),
    ]
)

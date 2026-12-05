/*
 * FileIO.swift
 *
 * POSIX file helpers shared by GPU file streaming (`TrieEncoder` and `WordCounter`):
 * readable-file validation, `EINTR`-safe reads, and atomic temporary-file replacement.
 */

import Foundation


enum FileIO {
    /* Opens `url` for reading and rejects directories before allocating any GPU or output state. */
    static func openReadableFile(_ url: URL) throws -> FileHandle {
        let handle = try FileHandle(forReadingFrom: url)
        var fileStat = stat()
        let statFailed = fstat(handle.fileDescriptor, &fileStat) != 0

        if statFailed {
            let posixCode = POSIXErrorCode(rawValue: errno) ?? .EIO
            try? handle.close()
            throw CocoaError(
                .fileReadUnknown,
                userInfo: [
                    NSFilePathErrorKey: url.path,
                    NSUnderlyingErrorKey: POSIXError(posixCode)
                ]
            )
        }

        let isDirectory = (fileStat.st_mode & S_IFMT) == S_IFDIR

        if isDirectory {
            try? handle.close()
            throw CocoaError(
                .fileReadUnknown,
                userInfo: [
                    NSFilePathErrorKey: url.path,
                    NSUnderlyingErrorKey: POSIXError(.EISDIR)
                ]
            )
        }

        return handle
    }


    /*
     * Reads up to `count` bytes from `descriptor` into `destination`, retrying on `EINTR`
     * until either `count` bytes are read or EOF is reached.
     */
    static func readUpTo(
        descriptor: Int32,
        path: String,
        into destination: UnsafeMutableRawPointer,
        count: Int
    ) throws -> (bytesRead: Int, endOfFile: Bool) {
        var totalRead = 0

        while totalRead < count {
            let bytesRead = read(descriptor, destination.advanced(by: totalRead), count - totalRead)

            if bytesRead < 0 {
                if errno == EINTR {
                    continue
                }

                let posixCode = POSIXErrorCode(rawValue: errno) ?? .EIO
                throw CocoaError(
                    .fileReadUnknown,
                    userInfo: [
                        NSFilePathErrorKey: path,
                        NSUnderlyingErrorKey: POSIXError(posixCode)
                    ]
                )
            }

            if bytesRead == 0 {
                return (totalRead, true)
            }

            totalRead += bytesRead
        }

        return (totalRead, false)
    }


    /*
     * Writes to `outputURL` via a sibling `.partial` file and atomic `rename(2)`.
     * When `allowSpecialSink` is true, character devices and FIFOs (e.g. `/dev/null`)
     * are written directly without a temporary file or rename.
     */
    static func writeAtomically<Result>(
        to outputURL: URL,
        allowSpecialSink: Bool = true,
        _ body: (FileHandle) throws -> Result
    ) throws -> Result {
        if allowSpecialSink {
            var outStat = stat()
            let outExists = stat(outputURL.path, &outStat) == 0
            let outType = outStat.st_mode & S_IFMT
            let isSpecialSink = outExists && (outType == S_IFCHR || outType == S_IFIFO)

            if isSpecialSink {
                let outHandle = try FileHandle(forWritingTo: outputURL)
                defer { try? outHandle.close() }
                return try body(outHandle)
            }
        }

        let tempName = ".\(outputURL.lastPathComponent).\(UUID().uuidString).partial"
        let partialURL = outputURL.deletingLastPathComponent().appendingPathComponent(tempName)
        let initialized = FileManager.default.createFile(atPath: partialURL.path, contents: nil)

        if !initialized {
            throw CocoaError(.fileWriteUnknown, userInfo: [NSFilePathErrorKey: partialURL.path])
        }

        var complete = false
        defer {
            if !complete {
                try? FileManager.default.removeItem(at: partialURL)
            }
        }

        let partialHandle = try FileHandle(forWritingTo: partialURL)
        defer { try? partialHandle.close() }

        let result = try body(partialHandle)
        try partialHandle.close()

        let renameFailed = rename(partialURL.path, outputURL.path) != 0

        if renameFailed {
            let posixCode = POSIXErrorCode(rawValue: errno) ?? .EIO
            throw CocoaError(
                .fileWriteUnknown,
                userInfo: [
                    NSFilePathErrorKey: outputURL.path,
                    NSUnderlyingErrorKey: POSIXError(posixCode)
                ]
            )
        }

        complete = true
        return result
    }
}

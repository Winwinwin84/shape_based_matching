#ifndef SHM_CODE2D_DECODE_H
#define SHM_CODE2D_DECODE_H
/*
 * code2d/code_decode.h — Track A phase A2: internal classical decode wrapper.
 *
 * NOT part of the public DLL ABI.  The public flat C API (A3, shm_code_decode)
 * lives in shm_api.h and is implemented on top of this wrapper.
 *
 * Every payload returned here comes from zxing-cpp, which validates the
 * Reed-Solomon/ECC of every decoded symbol before returning it.
 */

#include "shm_api.h"

#include <cstdint>
#include <string>
#include <vector>

namespace shm_code2d
{

/* 2D symbologies supported by the wrapper (stable values used by the public
 * SHM_CODE_FORMAT_* constants in A3).  Linear barcodes are intentionally not
 * part of Track A. */
enum CodeFormat : int32_t
{
    CODE_FMT_UNKNOWN = 0,
    CODE_FMT_QR = 1,
    CODE_FMT_DATAMATRIX = 2,
    CODE_FMT_MICRO_QR = 3,
    CODE_FMT_RMQR = 4,
    CODE_FMT_AZTEC = 5,
    CODE_FMT_PDF417 = 6,
    CODE_FMT_MAXICODE = 7,
};

/* Optional format filter bitmask (same bit order as CodeFormat - 1). */
enum CodeFormatMask : uint32_t
{
    CODE_FMT_MASK_QR = 1u << 0,
    CODE_FMT_MASK_DATAMATRIX = 1u << 1,
    CODE_FMT_MASK_MICRO_QR = 1u << 2,
    CODE_FMT_MASK_RMQR = 1u << 3,
    CODE_FMT_MASK_AZTEC = 1u << 4,
    CODE_FMT_MASK_PDF417 = 1u << 5,
    CODE_FMT_MASK_MAXICODE = 1u << 6,
    CODE_FMT_MASK_ALL = (1u << 7) - 1u,
    CODE_FMT_MASK_DEFAULT = CODE_FMT_MASK_QR | CODE_FMT_MASK_DATAMATRIX,
};

struct DecodePoint
{
    double x = 0.0;
    double y = 0.0;
};

/* One ECC-validated symbol found by the decoder. */
struct DecodeResult
{
    std::string text;               /* UTF-8 text (zxing TextMode::HRI, default) */
    std::vector<uint8_t> bytes;     /* raw content bytes without text transcoding */
    int32_t format = CODE_FMT_UNKNOWN;
    int32_t orientation = 0;        /* degrees, zxing convention (-180..180) */
    DecodePoint quad[4];            /* TL, TR, BR, BL in source image pixels */

    /* ECC / symbol metadata. */
    std::string ec_level;           /* QR: "L"/"M"/"Q"/"H"; empty if not applicable */
    std::string version;            /* QR version / DataMatrix symbol version */
    std::string symbology_identifier; /* e.g. "]Q1" / "]d1" */
    std::string content_type;       /* "Text" / "Binary" / "GS1" ... (zxing hint) */
    int32_t sequence_index = -1;    /* structured append index, -1 if none */
    int32_t sequence_size = -1;     /* structured append count, -1 if none */
    std::string sequence_id;        /* structured append id, if any */
    bool has_eci = false;
    bool is_mirrored = false;
    bool is_inverted = false;
    bool reader_init = false;

    /* Decoded module matrix (A16 grading input): modules_y rows x modules_x
     * columns, 1 = dark module, in the decoder's canonical orientation.
     * Empty when the symbology does not expose a matrix (zxing only provides
     * it for 2D codes decoded through a detector result). */
    std::vector<uint8_t> modules;
    int32_t modules_x = 0;
    int32_t modules_y = 0;
};

/* Decoder options.  Defaults match zxing-cpp's default reader behaviour
 * (try harder / rotate / invert / downscale on), restricted to QR + DM. */
struct DecodeOptions
{
    uint32_t format_mask = CODE_FMT_MASK_DEFAULT;
    int32_t max_symbols = 1;        /* 1..255, forwarded to zxing */
    bool try_harder = true;
    bool try_rotate = true;
    bool try_invert = true;
    bool try_downscale = true;
    bool is_pure = false;
    /* P1-C (external DM review, E1/E2): for frames that are NOT pre3-eligible
     * (tight ROIs around the code, huge frames) try a 1/3 box-average layer
     * first; on a miss the legacy path runs unchanged. Only effective with
     * try_harder (FAST keeps its single-pass contract). Fixes the tight-ROI
     * trap: dot-matrix codes 22/53 @ 25 ms -> 53/53 @ 0.3 ms. */
    bool adaptive3 = false;

    /* Optional ROI in source image pixels.  All four zero = whole image;
     * otherwise roi_width and roi_height must be > 0 and the rectangle must
     * lie fully inside the image.  Returned quads are translated back to
     * source-image coordinates. */
    int32_t roi_x = 0;
    int32_t roi_y = 0;
    int32_t roi_width = 0;
    int32_t roi_height = 0;
};

/*
 * Decode one 8-bit grayscale image.  gray is row-major; step is the row
 * stride in bytes (0 = width), must be >= width.  width/height are limited to
 * 1..65535 (zxing-cpp internal limit).
 *
 * Exception-isolated: all zxing-cpp calls and conversions are wrapped; no
 * C++ exception escapes this function.  Returns:
 *   SHM_OK             call succeeded; *out holds 0..max_symbols results
 *                      (an image with no readable code is SHM_OK + empty)
 *   SHM_ERR_INVALID_ARG bad pointer/dims/step/options/ROI
 *   SHM_ERR_INTERNAL   zxing-cpp threw or failed unexpectedly (error text set)
 * On any error *out is cleared (when non-null).  `error` is optional; on
 * success it is cleared.
 */
int decode_gray(const uint8_t *gray, int32_t width, int32_t height, int32_t step,
                const DecodeOptions &options, std::vector<DecodeResult> *out,
                std::string *error = nullptr) noexcept;

} // namespace shm_code2d

#endif /* SHM_CODE2D_DECODE_H */

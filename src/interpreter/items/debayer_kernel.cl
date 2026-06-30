/*
 * Malvar-He-Cutler high-quality linear interpolation demosaicing kernel.
 *
 * Based on:
 *   "HIGH-QUALITY LINEAR INTERPOLATION FOR DEMOSAICING OF
 *    BAYER-PATTERNED COLOR IMAGES"
 *   Henrique S. Malvar, Li-wei He, and Ross Cutler, 2004.
 *
 * Adapted from cldemosaic: https://github.com/nevion/cldemosaic
 * Copyright 2015 Jason Newton <nevion@gmail.com>  (MIT License)
 *
 * Modified to be self-contained (no external clcommons headers) and
 * to match OpenCV cv::ocl::Kernel argument convention:
 *
 *   KernelArg::ReadOnly(umat)  -> ptr, step_bytes, offset_bytes, rows, cols
 *   KernelArg::WriteOnly(umat) -> ptr, step_bytes, offset_bytes, rows, cols
 *
 * Compile-time macros:
 *   TILE_ROWS  - work-group height (default 4)
 *   TILE_COLS  - work-group width  (default 32)
 *
 * Output: BGR byte order (OpenCV convention).
 */

#ifndef TILE_ROWS
#define TILE_ROWS 4
#endif
#ifndef TILE_COLS
#define TILE_COLS 32
#endif

#define KERNEL_SIZE 5
#define HALF_K      2   /* KERNEL_SIZE / 2 */

#define APRON_ROWS  (TILE_ROWS + KERNEL_SIZE - 1)
#define APRON_COLS  (TILE_COLS + KERNEL_SIZE - 1)
#define N_APRON     (APRON_ROWS * APRON_COLS)
#define N_TILE      (TILE_ROWS * TILE_COLS)

/* Bayer pattern enum (identical to cldemosaic) */
#define BAYER_RGGB 0
#define BAYER_GRBG 1
#define BAYER_GBRG 2
#define BAYER_BGGR 3

/*
 * Reflect-101 border (OpenCV BORDER_REFLECT_101):
 *   idx=-1 -> 1, idx=-2 -> 2, idx=len -> len-2, etc.
 */
static inline int reflect101(int idx, int len)
{
    /* Odd reflection: distance from nearest edge pixel */
    if (idx < 0)    idx = -idx;
    if (idx >= len) idx = 2 * (len - 1) - idx;
    return idx;
}

static inline float safe_ratio(float num, float den)
{
    return den > 0.0f ? num / den : 0.0f;
}

/*
 * Tile-based Malvar-He-Cutler demosaicing kernel.
 *
 * Arguments (OpenCV KernelArg::ReadOnly/WriteOnly order):
 *   src        : __global const uchar*  - single-channel Bayer input
 *   src_step   : int                    - src bytes per row
 *   src_offset : int                    - byte offset into src buffer
 *   src_rows   : int                    - image height
 *   src_cols   : int                    - image width
 *   dst        : __global uchar*        - 3-channel BGR output
 *   dst_step   : int                    - dst bytes per row
 *   dst_offset : int                    - byte offset into dst buffer
 *   dst_rows   : int                    - (unused, same as src_rows)
 *   dst_cols   : int                    - (unused, same as src_cols)
 *   pattern    : int                    - Bayer enum above
 */
__kernel
__attribute__((reqd_work_group_size(TILE_COLS, TILE_ROWS, 1)))
void malvar_he_cutler_demosaic(
    __global const uchar* src, int src_step, int src_offset,
    int src_rows, int src_cols,
    __global       uchar* dst, int dst_step, int dst_offset,
    int dst_rows,  int dst_cols,
    int pattern)
{
    const int tile_col_block = get_group_id(0);
    const int tile_row_block = get_group_id(1);
    const int tile_col       = get_local_id(0);
    const int tile_row       = get_local_id(1);
    const int g_c            = get_global_id(0);
    const int g_r            = get_global_id(1);

    const bool valid = (g_r < src_rows) & (g_c < src_cols);

    /* ---- Fill shared-memory apron (vectorized + downsized to uchar) ---- */
    __local uchar apron[APRON_ROWS][APRON_COLS] __attribute__((aligned(4)));

    const int flat_id = tile_row * TILE_COLS + tile_col;
    const int num_threads = TILE_ROWS * TILE_COLS;

    // APRON_COLS is 36, which is 9 * 4. We can load 4 bytes at a time per row.
    // Total vector loads = (APRON_ROWS * APRON_COLS) / 4.
#define TOTAL_VEC_LOADS ((APRON_ROWS * APRON_COLS) / 4)
#define VECS_PER_ROW    (APRON_COLS / 4)

    for (int idx = flat_id; idx < TOTAL_VEC_LOADS; idx += num_threads)
    {
        const int ar = idx / VECS_PER_ROW;
        const int vec_c = idx % VECS_PER_ROW;
        const int ac_start = vec_c * 4;

        int gr = (ar + tile_row_block * TILE_ROWS) - HALF_K;
        gr = reflect101(gr, src_rows);

        int gc_start = (ac_start + tile_col_block * TILE_COLS) - HALF_K;

        uchar4 val;
        if (gc_start >= 0 && gc_start + 3 < src_cols) {
            val = vload4(0, src + src_offset + gr * src_step + gc_start);
        } else {
            val.x = src[src_offset + gr * src_step + reflect101(gc_start,     src_cols)];
            val.y = src[src_offset + gr * src_step + reflect101(gc_start + 1, src_cols)];
            val.z = src[src_offset + gr * src_step + reflect101(gc_start + 2, src_cols)];
            val.w = src[src_offset + gr * src_step + reflect101(gc_start + 3, src_cols)];
        }

        vstore4(val, 0, &apron[ar][ac_start]);
    }
#undef TOTAL_VEC_LOADS
#undef VECS_PER_ROW

    barrier(CLK_LOCAL_MEM_FENCE);

    if (!valid) return;

    /* Apron coordinates for this pixel */
    const int a_c = tile_col + HALF_K;
    const int a_r = tile_row + HALF_K;

    /* i = col, j = row — paper uses this convention */
    const int i = a_c;
    const int j = a_r;

#define F(_i, _j)  apron[(_j)][(_i)]

    const int Fij = F(i, j);

    /* Determine Bayer sub-pixel locations */
    const int red_col  = (pattern == BAYER_GRBG) | (pattern == BAYER_BGGR);
    const int red_row  = (pattern == BAYER_GBRG) | (pattern == BAYER_BGGR);
    const int blue_col = 1 - red_col;
    const int blue_row = 1 - red_row;

    const int r_mod_2 = g_r & 1;
    const int c_mod_2 = g_c & 1;

    const int in_red_row    = (r_mod_2 == red_row);
    const int in_blue_row   = (r_mod_2 == blue_row);
    const int is_red_pixel  = (r_mod_2 == red_row)  & (c_mod_2 == red_col);
    const int is_blue_pixel = (r_mod_2 == blue_row) & (c_mod_2 == blue_col);
    const int is_green      = !(is_red_pixel | is_blue_pixel);

    /* Macros to check pixel types at neighboring apron coordinates */
#define IS_RED_AT(_x, _y)   ((((g_r + (_y) - j) & 1) == red_row)  & (((g_c + (_x) - i) & 1) == red_col))
#define IS_BLUE_AT(_x, _y)  ((((g_r + (_y) - j) & 1) != red_row)  & (((g_c + (_x) - i) & 1) != red_col))
#define IS_GREEN_AT(_x, _y) (!(IS_RED_AT(_x, _y) | IS_BLUE_AT(_x, _y)))

    /* Bilinear Green helper macro */
#define BILINEAR_G_AT(_x, _y) \
    (IS_GREEN_AT(_x, _y) ? (float)F(_x, _y) : \
     ((float)(F((_x)-1, _y) + F((_x)+1, _y) + F(_x, (_y)-1) + F(_x, (_y)+1)) * 0.25f))

    uchar R, G, B;

#if defined(ALGO_BILINEAR)
    {
        float r_val = 0.0f, g_val = 0.0f, b_val = 0.0f;
        if (is_red_pixel) {
            r_val = Fij;
            g_val = (F(i-1, j) + F(i+1, j) + F(i, j-1) + F(i, j+1)) * 0.25f;
            b_val = (F(i-1, j-1) + F(i+1, j-1) + F(i-1, j+1) + F(i+1, j+1)) * 0.25f;
        } else if (is_blue_pixel) {
            b_val = Fij;
            g_val = (F(i-1, j) + F(i+1, j) + F(i, j-1) + F(i, j+1)) * 0.25f;
            r_val = (F(i-1, j-1) + F(i+1, j-1) + F(i-1, j+1) + F(i+1, j+1)) * 0.25f;
        } else if (is_green && in_red_row) {
            g_val = Fij;
            r_val = (F(i-1, j) + F(i+1, j)) * 0.5f;
            b_val = (F(i, j-1) + F(i, j+1)) * 0.5f;
        } else { // is_green && in_blue_row
            g_val = Fij;
            r_val = (F(i, j-1) + F(i, j+1)) * 0.5f;
            b_val = (F(i-1, j) + F(i+1, j)) * 0.5f;
        }
        R = (uchar)clamp((int)(r_val + 0.5f), 0, 255);
        G = (uchar)clamp((int)(g_val + 0.5f), 0, 255);
        B = (uchar)clamp((int)(b_val + 0.5f), 0, 255);
    }

#elif defined(ALGO_SMOOTH_HUE)
    {
        float r_val = 0.0f, g_val = 0.0f, b_val = 0.0f;
        if (is_red_pixel) {
            r_val = Fij;
            g_val = BILINEAR_G_AT(i, j);
            
            float g7  = BILINEAR_G_AT(i-1, j-1);
            float g9  = BILINEAR_G_AT(i+1, j-1);
            float g17 = BILINEAR_G_AT(i-1, j+1);
            float g19 = BILINEAR_G_AT(i+1, j+1);
            
            b_val = g_val * 0.25f * (
                safe_ratio(F(i-1, j-1), g7) +
                safe_ratio(F(i+1, j-1), g9) +
                safe_ratio(F(i-1, j+1), g17) +
                safe_ratio(F(i+1, j+1), g19)
            );
        } else if (is_blue_pixel) {
            b_val = Fij;
            g_val = BILINEAR_G_AT(i, j);
            
            float g7  = BILINEAR_G_AT(i-1, j-1);
            float g9  = BILINEAR_G_AT(i+1, j-1);
            float g17 = BILINEAR_G_AT(i-1, j+1);
            float g19 = BILINEAR_G_AT(i+1, j+1);
            
            r_val = g_val * 0.25f * (
                safe_ratio(F(i-1, j-1), g7) +
                safe_ratio(F(i+1, j-1), g9) +
                safe_ratio(F(i-1, j+1), g17) +
                safe_ratio(F(i+1, j+1), g19)
            );
        } else if (is_green && in_red_row) {
            g_val = Fij;
            float g12 = BILINEAR_G_AT(i-1, j);
            float g14 = BILINEAR_G_AT(i+1, j);
            float g8  = BILINEAR_G_AT(i, j-1);
            float g18 = BILINEAR_G_AT(i, j+1);
            
            r_val = g_val * 0.5f * (safe_ratio(F(i-1, j), g12) + safe_ratio(F(i+1, j), g14));
            b_val = g_val * 0.5f * (safe_ratio(F(i, j-1), g8)  + safe_ratio(F(i, j+1), g18));
        } else { // is_green && in_blue_row
            g_val = Fij;
            float g12 = BILINEAR_G_AT(i-1, j);
            float g14 = BILINEAR_G_AT(i+1, j);
            float g8  = BILINEAR_G_AT(i, j-1);
            float g18 = BILINEAR_G_AT(i, j+1);
            
            r_val = g_val * 0.5f * (safe_ratio(F(i, j-1), g8)  + safe_ratio(F(i, j+1), g18));
            b_val = g_val * 0.5f * (safe_ratio(F(i-1, j), g12) + safe_ratio(F(i+1, j), g14));
        }
        R = (uchar)clamp((int)(r_val + 0.5f), 0, 255);
        G = (uchar)clamp((int)(g_val + 0.5f), 0, 255);
        B = (uchar)clamp((int)(b_val + 0.5f), 0, 255);
    }

#elif defined(ALGO_EDGE_DIRECTED)
    {
        float r_val = 0.0f, g_val = 0.0f, b_val = 0.0f;
        if (is_red_pixel) {
            r_val = Fij;
            float gradH = abs((int)F(i-1, j) - (int)F(i+1, j) + 2 * (int)Fij - (int)F(i-2, j) - (int)F(i+2, j));
            float gradV = abs((int)F(i, j-1) - (int)F(i, j+1) + 2 * (int)Fij - (int)F(i, j-2) - (int)F(i, j+2));
            if (gradH < gradV) {
                g_val = (F(i-1, j) + F(i+1, j)) * 0.5f;
            } else if (gradV < gradH) {
                g_val = (F(i, j-1) + F(i, j+1)) * 0.5f;
            } else {
                g_val = (F(i-1, j) + F(i+1, j) + F(i, j-1) + F(i, j+1)) * 0.25f;
            }
            
            float g7  = BILINEAR_G_AT(i-1, j-1);
            float g9  = BILINEAR_G_AT(i+1, j-1);
            float g17 = BILINEAR_G_AT(i-1, j+1);
            float g19 = BILINEAR_G_AT(i+1, j+1);
            
            b_val = g_val + 0.25f * (
                ((float)F(i-1, j-1) - g7) +
                ((float)F(i+1, j-1) - g9) +
                ((float)F(i-1, j+1) - g17) +
                ((float)F(i+1, j+1) - g19)
            );
        } else if (is_blue_pixel) {
            b_val = Fij;
            float gradH = abs((int)F(i-1, j) - (int)F(i+1, j) + 2 * (int)Fij - (int)F(i-2, j) - (int)F(i+2, j));
            float gradV = abs((int)F(i, j-1) - (int)F(i, j+1) + 2 * (int)Fij - (int)F(i, j-2) - (int)F(i, j+2));
            if (gradH < gradV) {
                g_val = (F(i-1, j) + F(i+1, j)) * 0.5f;
            } else if (gradV < gradH) {
                g_val = (F(i, j-1) + F(i, j+1)) * 0.5f;
            } else {
                g_val = (F(i-1, j) + F(i+1, j) + F(i, j-1) + F(i, j+1)) * 0.25f;
            }
            
            float g7  = BILINEAR_G_AT(i-1, j-1);
            float g9  = BILINEAR_G_AT(i+1, j-1);
            float g17 = BILINEAR_G_AT(i-1, j+1);
            float g19 = BILINEAR_G_AT(i+1, j+1);
            
            r_val = g_val + 0.25f * (
                ((float)F(i-1, j-1) - g7) +
                ((float)F(i+1, j-1) - g9) +
                ((float)F(i-1, j+1) - g17) +
                ((float)F(i+1, j+1) - g19)
            );
        } else if (is_green && in_red_row) {
            g_val = Fij;
            float g12 = BILINEAR_G_AT(i-1, j);
            float g14 = BILINEAR_G_AT(i+1, j);
            float g8  = BILINEAR_G_AT(i, j-1);
            float g18 = BILINEAR_G_AT(i, j+1);
            
            r_val = g_val + 0.5f * (((float)F(i-1, j) - g12) + ((float)F(i+1, j) - g14));
            b_val = g_val + 0.5f * (((float)F(i, j-1) - g8)  + ((float)F(i, j+1) - g18));
        } else { // is_green && in_blue_row
            g_val = Fij;
            float g12 = BILINEAR_G_AT(i-1, j);
            float g14 = BILINEAR_G_AT(i+1, j);
            float g8  = BILINEAR_G_AT(i, j-1);
            float g18 = BILINEAR_G_AT(i, j+1);
            
            r_val = g_val + 0.5f * (((float)F(i, j-1) - g8)  + ((float)F(i, j+1) - g18));
            b_val = g_val + 0.5f * (((float)F(i-1, j) - g12) + ((float)F(i+1, j) - g14));
        }
        R = (uchar)clamp((int)(r_val + 0.5f), 0, 255);
        G = (uchar)clamp((int)(g_val + 0.5f), 0, 255);
        B = (uchar)clamp((int)(b_val + 0.5f), 0, 255);
    }

#else // Default: Malvar-He-Cutler
    {
        /* R1: symmetric 4,2,-1 cross — Green at R or B */
        const int R1 =
            (4*F(i,j)
             + 2*(F(i-1,j) + F(i+1,j) + F(i,j-1) + F(i,j+1))
             - F(i-2,j) - F(i+2,j) - F(i,j-2) - F(i,j+2)
            ) / 8;

        /* R2: left-right symmetric (theta) — R at G in red row, B at G in blue row */
        const int R2 =
            (  8*(F(i-1,j) + F(i+1,j))
             + 10*F(i,j)
             + F(i,j-2) + F(i,j+2)
             - 2*(F(i-1,j-1) + F(i+1,j-1) + F(i-1,j+1) + F(i+1,j+1)
                  + F(i-2,j)  + F(i+2,j))
            ) / 16;

        /* R3: top-bottom symmetric (phi) — R at G in blue row, B at G in red row */
        const int R3 =
            (  8*(F(i,j-1) + F(i,j+1))
             + 10*F(i,j)
             + F(i-2,j) + F(i+2,j)
             - 2*(F(i-1,j-1) + F(i+1,j-1) + F(i-1,j+1) + F(i+1,j+1)
                  + F(i,j-2)  + F(i,j+2))
            ) / 16;

        /* R4: symmetric 3/2 checker — R at B, B at R */
        const int R4 =
            (  12*F(i,j)
             - 3*(F(i-2,j) + F(i+2,j) + F(i,j-2) + F(i,j+2))
             + 4*(F(i-1,j-1) + F(i+1,j-1) + F(i-1,j+1) + F(i+1,j+1))
            ) / 16;

        R = (uchar)clamp(
            Fij * is_red_pixel
            + R4 * is_blue_pixel
            + R2 * (is_green & in_red_row)
            + R3 * (is_green & in_blue_row),
            0, 255);

        G = (uchar)clamp(
            Fij * is_green
            + R1 * (!is_green),
            0, 255);

        B = (uchar)clamp(
            Fij * is_blue_pixel
            + R4 * is_red_pixel
            + R3 * (is_green & in_red_row)
            + R2 * (is_green & in_blue_row),
            0, 255);
    }
#endif

#undef IS_RED_AT
#undef IS_BLUE_AT
#undef IS_GREEN_AT
#undef BILINEAR_G_AT
#undef F

    /* Write BGR output (OpenCV channel order) */
    const int dst_idx = dst_offset + g_r * dst_step + g_c * 3;
    dst[dst_idx + 0] = B;
    dst[dst_idx + 1] = G;
    dst[dst_idx + 2] = R;
}
}

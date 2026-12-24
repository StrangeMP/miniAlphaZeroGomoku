/*
Fast bitboard-based Renju forbidden-point checker (exact match to Rapfi's forbidden-point rules:
overline, double-four including single-line long open four, and recursive double-three).
*/

#include "forbid.hpp"
#include "config.hpp"
#include "utils.hpp"
#include <bit>
#include <cstdint>

namespace {

constexpr int N = Config::BOARD_SIZE;
constexpr int PAD = 5;
constexpr int NUM_DIAGS = 2 * N - 1;
constexpr int NUM_LINES = N + N + NUM_DIAGS + NUM_DIAGS;
constexpr int kCellStep[4] = {1, N, N + 1, N - 1};

struct CellLines {
  uint8_t line[4];
  uint8_t shift[4]; // bit position of cell minus PAD (so (line_bits >> shift) puts cell at bit PAD = 5)
};

constexpr std::array<CellLines, Config::BOARD_SQUARES> make_cell_lines() noexcept {
  std::array<CellLines, Config::BOARD_SQUARES> table{};
  for (int r = 0; r < N; ++r) {
    for (int c = 0; c < N; ++c) {
      CellLines info{};
      // Dir 0: horizontal (dr = 0, dc = 1)
      info.line[0] = static_cast<uint8_t>(r);
      info.shift[0] = static_cast<uint8_t>(c);
      // Dir 1: vertical (dr = 1, dc = 0)
      info.line[1] = static_cast<uint8_t>(N + c);
      info.shift[1] = static_cast<uint8_t>(r);
      // Dir 2: main diagonal (dr = 1, dc = 1)
      info.line[2] = static_cast<uint8_t>(2 * N + (r - c + (N - 1)));
      info.shift[2] = static_cast<uint8_t>(r < c ? r : c);
      // Dir 3: anti-diagonal (dr = 1, dc = -1)
      info.line[3] = static_cast<uint8_t>(2 * N + NUM_DIAGS + (r + c));
      info.shift[3] = static_cast<uint8_t>(r < (N - 1 - c) ? r : (N - 1 - c));
      table[static_cast<size_t>(r * N + c)] = info;
    }
  }
  return table;
}

constexpr uint32_t wall_mask_for_length(int len) noexcept {
  // Bits [0 .. PAD-1] are left wall (1), bits [PAD .. PAD+len-1] are board cells (0),
  // bits [PAD+len .. 31] are right wall (1).
  const uint32_t board_bits = ((1u << len) - 1u) << PAD;
  return ~board_bits;
}

constexpr std::array<uint32_t, NUM_LINES> make_initial_block_masks() noexcept {
  std::array<uint32_t, NUM_LINES> masks{};
  for (int i = 0; i < N; ++i) {
    masks[static_cast<size_t>(i)] = wall_mask_for_length(N);
    masks[static_cast<size_t>(N + i)] = wall_mask_for_length(N);
  }
  for (int d = 0; d < NUM_DIAGS; ++d) {
    const int diff = d - (N - 1);
    const int abs_diff = diff < 0 ? -diff : diff;
    const int len = N - abs_diff;
    masks[static_cast<size_t>(2 * N + d)] = wall_mask_for_length(len);
    masks[static_cast<size_t>(2 * N + NUM_DIAGS + d)] = wall_mask_for_length(len);
  }
  return masks;
}

constexpr auto kCellLines = make_cell_lines();
constexpr auto kInitialBlockMasks = make_initial_block_masks();

} // namespace

ForbidChecker::ForbidChecker(const Utils::Board &board) : line_block_(kInitialBlockMasks) {
  int blacks = 0;
  for (int r = 0; r < N; ++r) {
    const auto &row = board[r];
    const int row_base = r * N;
    for (int c = 0; c < N; ++c) {
      const auto stone = row[c];
      if (stone == Utils::EMPTY) {
        continue;
      }
      const auto &info = kCellLines[static_cast<size_t>(row_base + c)];
      if (stone == Utils::BLACK) {
        ++blacks;
        line_black_[info.line[0]] |= (1u << (info.shift[0] + PAD));
        line_black_[info.line[1]] |= (1u << (info.shift[1] + PAD));
        line_black_[info.line[2]] |= (1u << (info.shift[2] + PAD));
        line_black_[info.line[3]] |= (1u << (info.shift[3] + PAD));
      } else {
        line_block_[info.line[0]] |= (1u << (info.shift[0] + PAD));
        line_block_[info.line[1]] |= (1u << (info.shift[1] + PAD));
        line_block_[info.line[2]] |= (1u << (info.shift[2] + PAD));
        line_block_[info.line[3]] |= (1u << (info.shift[3] + PAD));
      }
    }
  }
  black_count_ = blacks;
}

void ForbidChecker::placeBlack(int idx) const noexcept {
  const auto &info = kCellLines[static_cast<size_t>(idx)];
  line_black_[info.line[0]] |= (1u << (info.shift[0] + PAD));
  line_black_[info.line[1]] |= (1u << (info.shift[1] + PAD));
  line_black_[info.line[2]] |= (1u << (info.shift[2] + PAD));
  line_black_[info.line[3]] |= (1u << (info.shift[3] + PAD));
}

void ForbidChecker::removeBlack(int idx) const noexcept {
  const auto &info = kCellLines[static_cast<size_t>(idx)];
  line_black_[info.line[0]] &= ~(1u << (info.shift[0] + PAD));
  line_black_[info.line[1]] &= ~(1u << (info.shift[1] + PAD));
  line_black_[info.line[2]] &= ~(1u << (info.shift[2] + PAD));
  line_black_[info.line[3]] &= ~(1u << (info.shift[3] + PAD));
}

bool ForbidChecker::isForbiddenImpl(int idx, bool reject_five) const noexcept {
  const auto &info = kCellLines[static_cast<size_t>(idx)];
  // Must be empty (check via Dir 0).
  const uint32_t center_bit = 1u << (info.shift[0] + PAD);
  if (((line_black_[info.line[0]] | line_block_[info.line[0]]) & center_bit) != 0u) {
    return false;
  }

  struct ThreeCand {
    int left_idx;
    int right_idx;
  };
  ThreeCand three_cands[4];
  int three_cand_count = 0;
  int four_count = 0;
  bool has_five = false;

  for (int d = 0; d < 4; ++d) {
    const uint32_t shift = info.shift[d];
    const uint32_t blk = (line_black_[info.line[d]] >> shift) & 0x7FFu; // 11-bit window [-5..+5], bit 5 = pos
    // Bits {1..4, 6..9} = distances {-4..-1, +1..+4}: fewer than 2 black stones cannot form 3/4/5/overline.
    const uint32_t near_blk = blk & 0x3DEu;
    if ((near_blk & (near_blk - 1u)) == 0u) {
      continue;
    }

    const int l_cnt = std::countl_one(blk << 27); // contiguous black stones in bits 4..0
    const int r_cnt = std::countr_one(blk >> 6);  // contiguous black stones in bits 6..10
    const int run = 1 + l_cnt + r_cnt;

    if (run > 5) {
      return true; // Overline
    }
    if (run == 5) {
      if (reject_five) {
        return true;
      }
      has_five = true;
      continue;
    }
    if (has_five) {
      continue;
    }

    const uint32_t block = (line_block_[info.line[d]] >> shift) & 0x7FFu;
    const uint32_t blk1 = blk | 0x20u; // with pos placed as BLACK
    const uint32_t occ1 = blk1 | block;

    const int L = 4 - l_cnt; // first non-black bit left of run (1..4)
    const int R = 6 + r_cnt; // first non-black bit right of run (6..9)
    const bool L_empty = ((occ1 >> L) & 1u) == 0u;
    const bool R_empty = ((occ1 >> R) & 1u) == 0u;
    const int ll_cnt = L_empty ? std::countl_one(blk1 << (32 - L)) : -1;
    const int rr_cnt = R_empty ? std::countr_one(blk1 >> (R + 1)) : -1;

    const int need_four = 4 - run;
    const int five_spots = (ll_cnt == need_four) + (rr_cnt == need_four);
    if (five_spots == 2 && run != 4) {
      four_count += 2; // Single-line OF_LONG (e.g. B _ B [pos] B _ B)
    } else if (five_spots >= 1) {
      four_count += 1;
    } else if (run <= 3) {
      // 1D open-three check: placing at L or R must yield an exact _ B B B B _ (OF_TRUE).
      const int need_three = 3 - run;
      const bool cand_L = (ll_cnt == need_three) && R_empty && (((occ1 >> (1 + r_cnt)) & 1u) == 0u) &&
                          (((blk1 >> r_cnt) & 1u) == 0u) && (((blk1 >> (7 + r_cnt)) & 1u) == 0u);
      const bool cand_R = (rr_cnt == need_three) && L_empty && (((occ1 >> (9 - l_cnt)) & 1u) == 0u) &&
                          (((blk1 >> (10 - l_cnt)) & 1u) == 0u) && (((blk1 >> (3 - l_cnt)) & 1u) == 0u);
      if (cand_L || cand_R) {
        three_cands[three_cand_count++] = {
            cand_L ? idx - (1 + l_cnt) * kCellStep[d] : -1,
            cand_R ? idx + (1 + r_cnt) * kCellStep[d] : -1,
        };
      }
    }
  }

  if (has_five) {
    return false;
  }
  if (four_count >= 2) {
    return true;
  }
  if (three_cand_count < 2) {
    return false;
  }

  // Verify at least 2 open-three directions have a legal (non-five, non-forbidden) open-four completion point.
  placeBlack(idx);
  int valid_threes = 0;
  for (int i = 0; i < three_cand_count; ++i) {
    const int remaining_dirs = three_cand_count - i;
    if (valid_threes + remaining_dirs < 2) {
      break;
    }
    const auto [left_idx, right_idx] = three_cands[i];
    bool is_open_three = false;
    if (left_idx >= 0 && !isForbiddenImpl(left_idx, true)) {
      is_open_three = true;
    } else if (right_idx >= 0 && !isForbiddenImpl(right_idx, true)) {
      is_open_three = true;
    }
    if (is_open_three && ++valid_threes >= 2) {
      removeBlack(idx);
      return true;
    }
  }
  removeBlack(idx);
  return false;
}

bool ForbidChecker::isForbidden(int index) const {
  if (black_count_ < 4 || static_cast<unsigned>(index) >= static_cast<unsigned>(Config::BOARD_SQUARES)) {
    return false;
  }
  return isForbiddenImpl(index, false);
}

bool ForbidChecker::isForbidden(int x, int y) const {
  if (black_count_ < 4 || static_cast<unsigned>(x) >= static_cast<unsigned>(N) ||
      static_cast<unsigned>(y) >= static_cast<unsigned>(N)) {
    return false;
  }
  return isForbiddenImpl(x * N + y, false);
}

bool ForbidChecker::isForbidden(Utils::Coord pos) const { return isForbidden(pos.first, pos.second); }

ForbidChecker::~ForbidChecker() = default;

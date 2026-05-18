#pragma once

#include <string_view>

namespace pi_cpp::smolvla {

inline constexpr std::string_view kModelName = "smolvla";
inline constexpr std::string_view kDefaultEngineDir = "assets/smolvla_base/engines";

inline constexpr std::string_view kPrefixEmbedStage = "prefix_embed";
inline constexpr std::string_view kPrefixLmStage = "prefix_lm";
inline constexpr std::string_view kSuffixStepStage = "suffix_step";
inline constexpr std::string_view kSuffixLoopStage = "suffix_loop";

inline constexpr std::string_view kPrefixEmbedEngine = "prefix_embed.engine";
inline constexpr std::string_view kPrefixLmEngine = "prefix_lm.engine";
inline constexpr std::string_view kSuffixStepEngine = "suffix_step.engine";

inline constexpr std::string_view kCamera1 = "camera1";
inline constexpr std::string_view kCamera2 = "camera2";
inline constexpr std::string_view kCamera3 = "camera3";
inline constexpr std::string_view kCamera1Mask = "camera1_mask";
inline constexpr std::string_view kCamera2Mask = "camera2_mask";
inline constexpr std::string_view kCamera3Mask = "camera3_mask";
inline constexpr std::string_view kLanguageTokens = "language_tokens";
inline constexpr std::string_view kLanguageMasks = "language_masks";
inline constexpr std::string_view kState = "state";

inline constexpr std::string_view kPrefixEmbs = "prefix_embs";
inline constexpr std::string_view kPrefixPadMasks = "prefix_pad_masks";
inline constexpr std::string_view kPrefixAttMasks = "prefix_att_masks";

inline constexpr std::string_view kSuffixStepInputXT = "x_t";
inline constexpr std::string_view kSuffixStepInputTimestep = "timestep";
inline constexpr std::string_view kSuffixStepOutputXTNext = "x_t_next";

inline constexpr int kDefaultActionDim = 6;
inline constexpr int kDefaultDenoiseSteps = 10;

struct SmolVlaModelProfile {
  int cameras = 3;
  int image_height = 512;
  int image_width = 512;
  int text_tokens = 48;
  int prefix_tokens = 241;
  int hidden = 960;
  int action_horizon = 50;
  int max_action_dim = 32;
  int action_dim = kDefaultActionDim;
  int layers = 16;
};

inline constexpr SmolVlaModelProfile kDefaultModelProfile{};

}  // namespace pi_cpp::smolvla

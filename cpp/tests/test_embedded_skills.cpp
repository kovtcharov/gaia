// Copyright(C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "../agents/gaiacpp/embedded_skills.h"
#include "support/unique_temp.h"

using namespace gaia;
namespace fs = std::filesystem;

namespace {

const unsigned char kSkill[] = "---\nname: demo\ndescription: Demo.\n---\n\nBody.\n";
const unsigned char kAsset[] = {0x00, 0xff, 0x10};
const EmbeddedSkillFile kPack[] = {
    {"demo/SKILL.md", kSkill, sizeof kSkill - 1},
    {"demo/assets/blob.bin", kAsset, sizeof kAsset},
    {"demo/empty.txt", kAsset, 0},
};

struct TempDir {
    fs::path path;
    TempDir() {
        std::mt19937_64 rng(std::random_device{}());
        path = fs::temp_directory_path() / testsupport::perProcess("gaia-embedded-skills-" + std::to_string(rng()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string slurp(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

TEST(EmbeddedSkills, AreUnpackedByteForByteIntoAFolderNamedByTheirDigest) {
    TempDir tmp;
    const std::string pack = unpackSkillFiles(kPack, 3, "abc123", tmp.path.u8string());

    EXPECT_EQ(fs::u8path(pack), tmp.path / "abc123");
    EXPECT_EQ(slurp(tmp.path / "abc123" / "demo" / "SKILL.md"),
              std::string(reinterpret_cast<const char*>(kSkill), sizeof kSkill - 1));
    EXPECT_EQ(slurp(tmp.path / "abc123" / "demo" / "assets" / "blob.bin"), std::string("\x00\xff\x10", 3));
    EXPECT_TRUE(fs::is_regular_file(tmp.path / "abc123" / "demo" / "empty.txt"));
    EXPECT_EQ(fs::file_size(tmp.path / "abc123" / "demo" / "empty.txt"), 0u);
    int entries = 0;
    for (const auto& e : fs::directory_iterator(tmp.path)) {
        (void)e;
        ++entries;
    }
    EXPECT_EQ(entries, 1);
}

TEST(EmbeddedSkills, OnlyTheOriginalInstructionsAndTheirAssetsQualifyForAutoLoad) {
    TempDir tmp;
    const auto pack = unpackSkillFiles(kPack, 3, "abc123", tmp.path.u8string());
    const auto dir = fs::u8path(pack) / "demo";
    auto skill = parseSkillFile(dir.u8string(), "agent-bundled");
    ASSERT_TRUE(matchesSkillPack(skill, pack, kPack, 3));
    auto different = skill;
    different.body += " extra";
    EXPECT_FALSE(matchesSkillPack(different, pack, kPack, 3));
    const auto other = unpackSkillFiles(kPack, 3, "adjacent", tmp.path.u8string());
    EXPECT_FALSE(matchesSkillPack(skill, other, kPack, 3));
    SkillLibrary lib({{"agent-bundled", pack}});
    lib.setBundleVerifier([&](const Skill& s) { return matchesSkillPack(s, pack, kPack, 3); });
    EXPECT_TRUE(lib.loadMatched("demo", 32768, false));
    std::ofstream(dir / "extra.py") << "different";
    EXPECT_FALSE(matchesSkillPack(skill, pack, kPack, 3));
    fs::remove(dir / "extra.py");
    std::ofstream(dir / "assets" / "blob.bin", std::ios::binary) << "xyz";
    EXPECT_FALSE(matchesSkillPack(skill, pack, kPack, 3));
    fs::remove(dir / "assets" / "blob.bin");
    EXPECT_FALSE(matchesSkillPack(skill, pack, kPack, 3));
    std::ofstream(dir / "assets" / "blob.bin", std::ios::binary).write(reinterpret_cast<const char*>(kAsset), 3);
    ASSERT_TRUE(matchesSkillPack(skill, pack, kPack, 3));
    std::ofstream(dir / "SKILL.md", std::ios::app) << "extra";
    EXPECT_FALSE(matchesSkillPack(skill, pack, kPack, 3));
    lib.beginSkillTurn(false);
    EXPECT_FALSE(lib.isLoaded("demo"));
    EXPECT_FALSE(lib.loadMatched("demo", 32768, false));
}

TEST(EmbeddedSkills, NonAdjacentFilesShareNestedDirectoriesInAnyOrder) {
    TempDir tmp;
    const EmbeddedSkillFile files[] = {
        {"demo/assets/icons/first.bin", kAsset, sizeof kAsset},
        {"index.txt", kAsset, 0},
        {"other/assets/second.bin", kAsset, sizeof kAsset},
        {"demo/SKILL.md", kSkill, sizeof kSkill - 1},
        {"demo/assets/icons/third.bin", kAsset, sizeof kAsset},
    };
    const auto pack = fs::u8path(unpackSkillFiles(files, std::size(files), "nested", tmp.path.u8string()));
    ASSERT_TRUE(fs::is_regular_file(pack / ".complete"));
    EXPECT_EQ(fs::file_size(pack / "index.txt"), 0u);
    EXPECT_EQ(fs::file_size(pack / "demo/SKILL.md"), sizeof kSkill - 1);
    for (const auto* asset : {"demo/assets/icons/first.bin", "other/assets/second.bin",
                              "demo/assets/icons/third.bin"}) {
        EXPECT_EQ(slurp(pack / asset), std::string("\x00\xff\x10", 3));
    }
}

TEST(EmbeddedSkills, DirectoryFailureLeavesNoPartialPackAndTheNextLaunchCanRetry) {
    TempDir tmp;
    const EmbeddedSkillFile conflict[] = {
        {"demo/assets", kAsset, sizeof kAsset},
        {"demo/assets/blob.bin", kAsset, sizeof kAsset},
    };
    EXPECT_THROW(unpackSkillFiles(conflict, std::size(conflict), "retry", tmp.path.u8string()), std::runtime_error);
    EXPECT_FALSE(fs::exists(tmp.path / "retry"));
    for (const auto& entry : fs::directory_iterator(tmp.path)) {
        EXPECT_NE(entry.path().filename().u8string().find(".unpacking-"), 0u);
    }
    const auto pack = fs::u8path(unpackSkillFiles(kPack, std::size(kPack), "retry", tmp.path.u8string()));
    EXPECT_TRUE(fs::is_regular_file(pack / ".complete"));
    EXPECT_EQ(slurp(pack / "demo/assets/blob.bin"), std::string("\x00\xff\x10", 3));
}

TEST(EmbeddedSkills, ACompletePackIsNotWrittenAgain) {
    TempDir tmp;
    const std::string pack = unpackSkillFiles(kPack, 3, "abc123", tmp.path.u8string());
    std::ofstream(fs::u8path(pack) / "demo" / "SKILL.md") << "edited";

    EXPECT_EQ(unpackSkillFiles(kPack, 3, "abc123", tmp.path.u8string()), pack);
    EXPECT_EQ(slurp(fs::u8path(pack) / "demo" / "SKILL.md"), "edited");
}

TEST(EmbeddedSkills, ConcurrentColdStartsUnpackThePackOnlyOnce) {
    TempDir tmp;
    std::vector<std::string> paths;
    for (int i = 0; i < 64; ++i) paths.push_back("skill-" + std::to_string(i) + "/SKILL.md");
    std::vector<EmbeddedSkillFile> files;
    for (const auto& path : paths) files.push_back({path.c_str(), kSkill, sizeof kSkill - 1});

    std::vector<std::future<std::string>> starts;
    std::promise<void> go;
    auto gate = go.get_future().share();
    for (int i = 0; i < 4; ++i) {
        starts.push_back(std::async(std::launch::async, [&, gate] {
            gate.wait();
            return unpackSkillFiles(files.data(), files.size(), "same", tmp.path.u8string());
        }));
    }
    go.set_value();
    // A second staging name, even briefly, means a second copy of the whole pack.
    std::string staging;
    for (auto& start : starts) {
        while (start.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready) {
            for (const auto& entry : fs::directory_iterator(tmp.path)) {
                const auto leaf = entry.path().filename().u8string();
                if (leaf.rfind(".unpacking-", 0) != 0) continue;
                if (staging.empty()) staging = leaf;
                ASSERT_EQ(staging, leaf);
            }
        }
        EXPECT_EQ(fs::u8path(start.get()), tmp.path / "same");
        EXPECT_TRUE(fs::is_regular_file(tmp.path / "same" / ".complete"));
    }
    for (const auto& path : paths) {
        EXPECT_EQ(slurp(tmp.path / "same" / path),
                  std::string(reinterpret_cast<const char*>(kSkill), sizeof kSkill - 1));
    }
}

TEST(EmbeddedSkills, APackLeftHalfWrittenIsReplaced) {
    TempDir tmp;
    fs::create_directories(tmp.path / "abc123" / "demo");
    std::ofstream(tmp.path / "abc123" / "demo" / "SKILL.md") << "half";

    const std::string pack = unpackSkillFiles(kPack, 3, "abc123", tmp.path.u8string());
    EXPECT_NE(slurp(fs::u8path(pack) / "demo" / "SKILL.md").find("name: demo"), std::string::npos);
    EXPECT_TRUE(fs::is_regular_file(fs::u8path(pack) / "demo" / "assets" / "blob.bin"));
}

TEST(EmbeddedSkills, AFolderThatCantBeWrittenIsAnErrorNotAnEmptyPack) {
    TempDir tmp;
    const fs::path notAFolder = tmp.path / "cache";
    std::ofstream(notAFolder) << "a file where the cache folder should be";

    EXPECT_THROW(unpackSkillFiles(kPack, 3, "abc123", notAFolder.u8string()), std::runtime_error);
}

TEST(EmbeddedSkills, RejectsUnsafeDigest) {
    TempDir tmp;
    for (const char* bad : {"", ".", "..", "../escape", "a/b", "a\\b"}) {
        EXPECT_THROW(unpackSkillFiles(kPack, 3, bad, tmp.path.u8string()), std::runtime_error) << bad;
    }
}

// The unit-test build carries no pack, so in-process agent tests keep an empty skill list.
TEST(EmbeddedSkills, ABinaryBuiltWithoutThePackUnpacksNothing) {
    TempDir tmp;
    EXPECT_FALSE(hasEmbeddedSkills());
    EXPECT_EQ(materializeEmbeddedSkills(tmp.path.u8string()), "");
    EXPECT_TRUE(fs::is_empty(tmp.path));
}

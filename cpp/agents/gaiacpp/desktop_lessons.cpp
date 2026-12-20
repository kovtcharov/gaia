// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#include "desktop_lessons.h"

#include <regex>
#include <stdexcept>

#include "text_util.h"

namespace gaia {
namespace {
json stopped(const std::string& reason) {
    return {{"status", "error"}, {"error", reason}};
}

std::string spoken(std::string text) {
    text = detail::lowerAscii(detail::trim(text));
    while (!text.empty() && (text.back() == '.' || text.back() == '!')) text.pop_back();
    return text;
}

json preview(const DesktopWorkflow& lesson) {
    json steps = json::array();
    for (const auto& step : lesson.steps)
        steps.push_back({{"action", step.at("action")}, {"label", step.at("label")}});
    return {{"name", lesson.name}, {"app", "app:" + lesson.app}, {"steps", steps}};
}
}  // namespace

std::string DesktopLessons::replayName(const std::string& request) {
    const auto text = spoken(request);
    for (const std::string prefix : {"run ", "replay "})
        if (text.rfind(prefix, 0) == 0) return text.substr(prefix.size());
    return {};
}

bool DesktopLessons::requested(const std::string& request, bool hasDraft, MemoryStore& memory) {
    if (request.size() > 512) return false;
    const auto text = spoken(request);
    if (text.find("desktop workflow") != std::string::npos && replayName(request).empty()) return true;
    if (hasDraft && text.rfind("save ", 0) == 0) return true;
    for (const std::string prefix : {"run ", "replay ", "forget "}) {
        if (text.rfind(prefix, 0) != 0) continue;
        try {
            return memory.desktopWorkflow("", text.substr(prefix.size())).has_value();
        } catch (const std::invalid_argument&) {
            // Ambiguous or invalid names require the full conversation.
            return false;
        }
    }
    return false;
}

json DesktopLessons::validate(const json& args) {
    const auto app = args.value("app", "");
    const auto name = detail::trim(args.value("query", ""));
    const auto action = args.value("value", "");
    const auto control = args.value("control", "");
    static const std::regex address(R"(app:[a-z0-9_.+-]+)");
    const bool byName = app.empty() && (action == "run" || action == "review" || action == "forget" ||
                                        action == "save" || action == "discard");
    if ((!byName && !std::regex_match(app, address)) || app == "app:managedchrome" ||
        name.empty() || name.size() > 100 || spoken(name).empty() ||
        name.find_first_of("\r\n\t") != std::string::npos ||
        !MemoryStore::refusalFor(name).empty() || !MemoryStore::modelMarkupRefusal(name).empty())
        throw std::invalid_argument("Use a native app address and a short workflow name in query.");
    json safe = {{"operation","workflow"}, {"app",app}, {"query",name}, {"value",action}};
    if (action == "save" || action == "discard" || action == "run" || action == "review" || action == "forget") {
        if (!control.empty()) throw std::invalid_argument("Only teaching a step takes a control.");
    } else {
        if (control.empty() || (action != "press" && action != "click" && action != "select" &&
                                action != "expand" && action != "collapse"))
            throw std::invalid_argument("Teach a listed button with its supported action and control reference.");
        safe["control"] = control;
    }
    return safe;
}

json DesktopLessons::handle(const json& args, const std::string& request, long turn,
                            MemoryStore& memory, const Available& available, const Dispatch& dispatch) {
    if (!available()) return stopped("Workflow memory is unavailable.");
    const auto address = args.at("app").get<std::string>();
    const auto app = address.empty() ? std::string{} : address.substr(4);
    const auto name = args.at("query").get<std::string>();
    const auto action = args.at("value").get<std::string>();
    const auto command = spoken(request);
    const auto key = spoken(name);
    const auto epoch = memory.eraseCount();
    if (draft_ && draft_->epoch != epoch) draft_.reset();
    const bool matches = draft_ && (app.empty() || draft_->workflow.app == app) &&
                         detail::lowerAscii(draft_->workflow.name) == detail::lowerAscii(name);
    if (action == "discard") {
        if (!matches) return stopped("No matching draft in this chat.");
        draft_.reset();
        return {{"discarded",name}};
    }
    if (action == "save") {
        if (!matches || turn <= draft_->edited || command != "save " + key)
            return stopped("Review the draft first, then say Save followed by its name.");
        if (!available()) return stopped("Memory is unavailable.");
        memory.saveDesktopWorkflow(draft_->workflow, draft_->epoch);
        draft_.reset();
        return {{"saved",name}};
    }
    if (action == "review" && matches) return preview(draft_->workflow);
    std::optional<DesktopWorkflow> saved;
    try {
        saved = memory.desktopWorkflow(app, name);
    } catch (const std::invalid_argument& error) {
        return stopped(error.what());
    }
    if (action == "review") {
        return saved ? preview(*saved) : stopped("No matching workflow.");
    }
    if (action == "forget") {
        if (command != "forget " + key || !saved || !available() ||
            !memory.forgetDesktopWorkflow(saved->app, name, saved->revision))
            return stopped("To forget a saved workflow say Forget followed by its exact name.");
        if (matches) draft_.reset();
        return {{"forgotten",name}};
    }
    if (action == "run") {
        if (!saved || matches) return stopped("No saved workflow ready. Review the draft or check the name.");
        if (command != "run " + key && command != "replay " + key)
            return stopped("Say Run followed by the exact workflow name.");
        if (attempted_ == turn) return stopped("Already attempted this turn. Check the app before continuing.");
        attempted_ = turn;
        size_t done = 0;
        for (const auto& step : saved->steps) {
            if (!available()) return stopped("Stopped before the next step.");
            const auto current = memory.desktopWorkflow(app, name);
            if (!current || current->app != saved->app || current->revision != saved->revision)
                return stopped("The workflow changed. Stopped before the next step.");
            const auto result = dispatch({{"operation","replay_target"}, {"app","app:" + saved->app},
                                          {"_first_step",done == 0}, {"target",step}});
            if (!result.value("confirmed",false) || result.contains("error")) {
                // Keep the original input-interruption code recognizable to
                // the harness. No additional inference or automatic retry.
                auto failure = stopped(result.value("error",result.value("detail","Step not confirmed.")));
                failure["workflow_stopped"] = true;
                failure["completed"] = done;
                failure["step"] = step.at("label");
                return failure;
            }
            ++done;
        }
        return {{"confirmed",true},{"completed",done},{"name",name}};
    }
    if (draft_ && !matches) return stopped("Finish or discard the existing draft first.");
    if (matches && draft_->workflow.steps.size() >= 128) return stopped("This draft is full.");
    auto result = dispatch({{"operation","capture_target"}, {"app",address},
                            {"action",action}, {"control",args.at("control")}});
    if (!result.contains("target")) return stopped(result.value("error","No live target found."));
    const auto& target = result.at("target");
    if (target.at("app") != app || target.at("action") != action || !available() || memory.eraseCount() != epoch)
        return stopped("The app or memory changed. Show the step again.");
    if (!draft_) draft_ = Draft{{app,name,json::array(),saved ? saved->revision : 0},epoch,turn};
    draft_->workflow.steps.push_back(target);
    draft_->edited = turn;
    auto review = preview(draft_->workflow);
    review["draft"] = true;
    review["replaces_existing"] = draft_->workflow.revision != 0;
    review["note"] = "Show these steps for review. No action sent. To save, say Save " + draft_->workflow.name;
    return review;
}
}  // namespace gaia

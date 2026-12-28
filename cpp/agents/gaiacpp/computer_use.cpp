// Copyright(C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

#include "computer_use.h"

#include <algorithm>
#include <ctime>
#include <chrono>
#include <thread>
#include <filesystem>
#include <iterator>
#include <map>
#include <regex>
#include <set>
#include <sstream>

#include <gaia/process.h>
#include <gaia/types.h>
#include <gaia/utf8.h>
#include <gaia/visible_text.h>

#include "path_utils.h"
#include "text_util.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#include <climits>
#else
#include <unistd.h>
#include <climits>
#endif

namespace gaia {

namespace fs = std::filesystem;

bool desktopInputError(const json& error) {
    return error == "The user is active. Pause until they ask to resume." ||
           error == "The user resumed control. Recheck the target when idle." ||
           error == "User input interrupted the action. Check the current app and result before continuing. "
                    "Do not replay a previous action.";
}

static std::string recordId(const std::string& request, bool* mayContinue, bool direct) {
    if (mayContinue) *mayContinue = false;
    // Only a single literal identifier in the user's turn can restrict the worker.
    if (request.size() > 2048) return {};
    static const std::regex id(
        R"id(\bid(?:\s+|\s*[:=#]\s*)(?:"([^"\r\n]{1,256})"|([a-z0-9][a-z0-9_-]{0,63}))(?=$|[\s,;!?)]|[.:](?:\s|$)))id",
        std::regex::icase);
    static const std::regex another(
        R"(^\s*(?:,\s*(?:and\s+|or\s+)?|(?:and|or|to|through)\s+|[-/]\s*)(?:[a-z_-]*\d))",
        std::regex::icase);
    static const std::regex negated(R"(\b(?:except|excluding|not|avoid)\s+(?:the\s+)?$)", std::regex::icase);
    // Keep an unquoted continuation as part of the key, even if the longer
    // row is off screen. Match the user's bytes, including non-ASCII names.
    // A clause can follow a key. Ask the worker to check for collisions
    // before using the shorter reading. Quotes make that boundary explicit.
    static const std::regex clause(
        R"(\s+(?:(?:only\s+)?if|unless|once|again|visible|available|has|have|is|was|does|in|on|from|and|or|please)(?=\s|$))",
        std::regex::icase);
    bool continued = false;
    std::string key;
    for (auto it = std::sregex_iterator(request.begin(), request.end(), id);
         it != std::sregex_iterator(); ++it) {
        const bool quoted = (*it)[1].matched;
        auto value = it->str(quoted ? 1 : 2);
        if (!direct && !quoted && value.find_first_of("0123456789") == std::string::npos) continue;
        const auto rest = it->suffix().str();
        if (std::regex_search(rest, another) || std::regex_search(it->prefix().str(), negated)) return {};
        if (!quoted && !rest.empty() && (rest.front() == ' ' || rest.front() == '\t')) {
            auto tail = rest.substr(0, rest.find_first_of(",;:!?)]\r\n"));
            static const std::regex sentenceEnd(R"(\.(?:\s|$))");
            std::smatch stop;
            if (std::regex_search(tail, stop, sentenceEnd)) tail.resize(static_cast<std::size_t>(stop.position()));
            std::smatch boundary;
            if (std::regex_search(tail, boundary, clause)) {
                tail.resize(static_cast<std::size_t>(boundary.position()));
                continued = true;
            }
            value = detail::trim(value + tail);
        }
        if (!key.empty() && key != value) return {};
        key = value;
    }
    if (mayContinue) *mayContinue = continued;
    return key;
}

std::string desktopRecordId(const std::string& request, bool* mayContinue) {
    return recordId(request, mayContinue, false);
}

// A mixed-source question needs the file tools as well as the window. A
// filename can also be a cell value ("click Preview for report.xlsx").
static bool recordFileSource(const std::string& request) {
    static const std::regex source(
        R"(\b(?:match(?:es|ing)?|against|compare|using|use|read|with|from|in|see|consult|according to|based on|and|plus|save|write|to)\s+[^,?!;\n]{0,100}\.(?:tsv|csv|ods|xlsx?|xlsm|txt|md|pdf|docx?|jsonl?|xml|html?|pptx?)\b)",
        std::regex::icase);
    return std::regex_search(request, source);
}

// Identify a singular final selection. Leave the ranking itself to the model.
// Ambiguous or multi-record instructions must still allow navigation.
static bool leaveOneRecordOpen(const std::string& request) {
    static const std::regex choice(
        R"(\b(?:keep|leave)\s+(?:(?:only|just)\s+)?(?:it|this|that|one|(?:this|that|the)\s+(?:[a-z-]{1,20}\s+){0,3}(?:one|row|record|ticket|message|entry|item|order|invoice))\s+open\b)",
        std::regex::icase);
    std::smatch match;
    if (!std::regex_search(request, match, choice)) return false;
    const auto prefix = match.prefix().str();
    static const std::regex command(
        R"((?:^|[,.!?;]\s*|\b(?:and|then|please|(?:can|could|would|will) you)\s+)(?:please\s+)?$)",
        std::regex::icase);
    static const std::regex readOnly(
        R"(\b(?:without\s+(?:clicking|opening)|read[- ]only|no\s+(?:input|clicks?)|(?:do\s+not|don(?:'|’)?t|never)\s+(?:ever\s+)?(?:click|press|open)(?:\s+(?:or\s+change\s+)?(?:anything(?!\s+else\b)|it|them|that|any\s+(?:buttons?|rows?|controls?|records?|items?|links?))|(?=\s*[.!?]|\s*$)))\b)",
        std::regex::icase);
    if (!std::regex_search(prefix, command) || std::regex_search(request, readOnly)) return false;

    // Count "click View" as one command. A later prohibition such as
    // "don't open anything else" adds no other requested action.
    static const std::regex literal(
        R"(\b(?:click|press)\s+(?:the\s+)?["']?(?:open|view|preview|inspect|select|expand)\b)", std::regex::icase);
    static const std::regex negative(
        R"(\b(?:do not|don(?:'|’)?t|never)\s+(?:ever\s+)?(?:open|click|press|visit|view|inspect|preview|select|expand)\b)", std::regex::icase);
    const auto before = std::regex_replace(std::regex_replace(prefix, negative, ""), literal, "click");
    const auto after = std::regex_replace(match.suffix().str(), negative, "");
    static const std::regex another(
        R"(\b(?:open|click|press|visit|view|inspect|preview|select|expand|keep|leave)\b)", std::regex::icase);
    if (std::regex_search(after, another)) return false;
    std::smatch action;
    if (!std::regex_search(before, action, another)) return true;
    const auto rest = action.suffix().str();
    if (std::regex_search(rest, another)) return false;
    const auto clause = rest.substr(0, rest.find_first_of(".!?;\n"));
    static const std::regex many(
        R"(\b(?:all|every|both|each|several|two|three|multiple|rows|records|tickets|messages|entries|items|orders|invoices)\b|(?:^|\b(?:top|first|last)\b)\s*\d+\b|(?:,|&|\band\b)\s+\S+)",
        std::regex::icase);
    return !std::regex_search(clause, many);
}

DesktopRecordTarget desktopRecordTarget(const std::string& request) {
    if (request.empty() || request.size() > 2048) return {};
    // Bind only a literal action, not a description like "click the
    // matching button". A negative clause can never supply the target.
    static const std::regex button(
        R"btn(\b(?:click|press)\s+(?:the\s+)?(?:"([^"\r\n]{1,64})"|'([^'\r\n]{1,64})'|([a-z][a-z0-9_-]{0,31}))(?:\s+button)?(?:\s+once)?\s+(?:for|on|beside|next to|if|when|in)\s+)btn",
        std::regex::icase);
    static const std::regex negated(R"(\b(?:not|don(?:'|’)?t|never|avoid|without)\s+(?:ever\s+)?$)",
                                    std::regex::icase);
    DesktopRecordTarget target;
    std::string afterButton;
    for (auto it = std::sregex_iterator(request.begin(), request.end(), button);
         it != std::sregex_iterator(); ++it) {
        if (std::regex_search(it->prefix().str(), negated)) continue;
        if (!target.button.empty()) return {};  // No single target for multiple commands.
        target.button = it->str((*it)[1].matched ? 1 : (*it)[2].matched ? 2 : 3);
        afterButton = it->suffix().str();
    }
    // Mixed requests can contain IDs belonging to another source. Only
    // attach the ID governed by this verb, including quoted compound IDs.
    static const std::regex direct(
        R"(^(?:the\s+)?(?:(?:row|order|record|item|ticket)\s+)?id\b)", std::regex::icase);
    if (std::regex_search(afterButton, direct)) {
        static const std::regex boundary(
            R"end("[^"\r\n]*"|[;!?\r\n]|\.(?=\s|$)|\b(?:and\s+)?then\s+|\band\s+(?:read|open|write|save|check)\s+)end",
            std::regex::icase);
        auto end = afterButton.size();
        for (auto it = std::sregex_iterator(afterButton.begin(), afterButton.end(), boundary);
             it != std::sregex_iterator(); ++it) {
            if (it->str().front() == '"') continue;
            end = static_cast<std::size_t>(it->position());
            break;
        }
        target.key = recordId(afterButton.substr(0, end), &target.mayContinue, true);
    } else if (desktopRecordRequest(request)) {
        target.key = desktopRecordId(request, &target.mayContinue);
    }
    target.keepOpen = leaveOneRecordOpen(request);
    return target;
}

std::vector<std::string> desktopExcludedRecordActions(const std::string& request) {
    // Keep a constraint such as "don't send anything or close any orders"
    // attached to the action, even when several buttons share the right key.
    // Only extend a prohibition through an explicit alternative in this clause.
    if (request.empty() || request.size() > 4096) return {};
    const auto text = detail::lowerAscii(request);
    static const std::regex negative(R"(\b(?:do\s+not|don(?:'|’)?t|never)\s+)");
    static const std::regex action(
        R"act((?:^|\b(?:or|nor)\s+)(?:ever\s+)?(?:(?:click|press|select|choose)\s+(?:the\s+)?)?["']?([a-z]{2,32})\b)act");
    std::vector<std::string> verbs;
    for (auto it = std::sregex_iterator(text.begin(), text.end(), negative);
         it != std::sregex_iterator(); ++it) {
        auto clause = it->suffix().str().substr(0, 192);
        clause = clause.substr(0, clause.find_first_of(".!?;:\r\n"));
        for (auto word = std::sregex_iterator(clause.begin(), clause.end(), action);
             word != std::sregex_iterator(); ++word) {
            const auto verb = word->str(1);
            if (std::find(verbs.begin(), verbs.end(), verb) == verbs.end()) verbs.push_back(verb);
        }
    }
    return verbs;
}

bool desktopRecordRequest(const std::string& request) {
    if (request.empty() || request.size() > 512) return false;
    const auto text = detail::lowerAscii(request);
    if (recordFileSource(text)) return false;
    static const std::regex surface(
        R"(\b(?:desktop app|running app|pc_app|app:[a-z0-9]|(?:in|on|from) +(?:the +)?[a-z0-9_+ -]{1,42} +(?:window|app)\b))");
    static const std::regex record(R"(\b(?:rows?|records?|columns?)\b)");
    static const std::regex intent(
        R"(\b(?:how many|count|what|which|where|when|who|is|are|does|do|find|read|show|check|look|click|press|inspect)\b)");
    static const std::regex other(
        R"(\b(?:then|also|website|browser|workbook|spreadsheet|screenshot|visual|drag|scroll|type(?! +(?:column|field)\b)|edit|save|reorder|download|upload|workflow|install|code|script|send|compose|write|create|delete|copy|paste|move|export|import|schedule|sort|filter|file system)\b|\.(?:ods|xlsx?|csv)\b|(?:^|[,.;]\s*)(?:(?:please|and)\s+)?(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?(?:launch|start|open|list apps)\b)");
    return std::regex_search(text, surface) && std::regex_search(text, intent) &&
           !std::regex_search(text, other) &&
           (std::regex_search(text, record) || !desktopRecordId(request).empty());
}

DesktopControlWindow desktopControlWindow(const std::string& request) {
    if (request.empty() || request.size() > 260) return {};
    if (recordFileSource(request)) return {};
    // A literal app window is enough to start with its visible controls. Avoid
    // the inventory of all running windows even for questions without an ID.
    static const std::regex target(
        R"(^(?:please +)?(?:in|from|on) +(?:the +)?([a-z0-9][a-z0-9 _+-]{0,38}) +window, +(?:please +)?(what|when|which|where|who|is|are|does|how many|how much|click|press|read|check|inspect)\b)",
        std::regex::icase);
    static const std::regex mixed(
        R"(\b(?:another|then|also|launch|website|browser|web|image|screenshot|visual|pixel|icon|toolbar|menu|drag|scroll|type|edit|save|download|upload|workflow|install|script|send|compose|write|create|copy|paste|move|export|import|schedule|sort|filter|workbook|worksheet)\b|\b(?:and|or) +(?:open|start|run|switch|click|press|toggle|choose|select)\b)",
        std::regex::icase);
    static const std::regex ambiguous(
        R"(\b(?:this|that|current|active|open|my|the|a|another|first|second|and|or|window)\b)", std::regex::icase);
    std::smatch match;
    if (!std::regex_search(request, match, target) || std::regex_search(match.suffix().str(), mixed) ||
        std::regex_search(match.str(1), ambiguous)) return {};
    const auto verb = detail::lowerAscii(match.str(2));
    return {detail::trim(match.str(1)), verb != "click" && verb != "press"};
}

std::string desktopWindowTitle(const std::string& request) {
    if (request.size() > 512) return {};
    // Quoted window titles or a single filename directly before "window".
    // Other mentions (e.g. a file to save) are not window selectors.
    static const std::regex named(
        R"win(\b(?:in|on|from) +the +([a-z0-9_][a-z0-9_ .-]{0,144}?\.[a-z0-9]{1,12}) +window\b|)win"
        R"win((?:"([^"\r\n|]{1,160})"|(?:^|[\s(])([a-z0-9_][a-z0-9_.-]{0,144}\.[a-z0-9]{1,12}))\s+window\b|\bwindow\s+(?:named|titled|called)\s+"([^"\r\n|]{1,160})")win",
        std::regex::icase);
    auto it = std::sregex_iterator(request.begin(), request.end(), named);
    const auto end = std::sregex_iterator();
    if (it == end) return {};
    const auto first = *it;
    if (++it != end) return {};
    // An explicit determiner bounds a filename containing spaces. Never
    // swallow two selectors or a list of files as a single document name.
    static const std::regex ambiguous(R"(\bwindow\b|\.[a-z0-9]+ +(?:and|or) +)", std::regex::icase);
    if (first[1].matched && std::regex_search(first.str(1), ambiguous)) return {};
    return detail::trim(first.str(1) + first.str(2) + first.str(3) + first.str(4));
}

WorkbookComparison workbookComparison(const std::string& request) {
    if (request.size() < 22 || request.size() > 240) return {};
    const auto text = detail::trim(request);
    const auto words = detail::lowerAscii(text);
    const bool filenames = words.find(".xls") != std::string::npos || words.find(".ods") != std::string::npos;
    if (!filenames && (words.find("compare ") == std::string::npos || words.find(" and ") == std::string::npos))
        return {};
    if (words.find("cell") == std::string::npos && words.find("formula") == std::string::npos &&
        words.find("value") == std::string::npos && words.find("number") == std::string::npos) return {};
    // Bind both captions from a single request. The SDK resolves spoken
    // names against open Calc windows before activating either workbook.
    static const std::string title = R"(([a-z0-9][a-z0-9 _-]{0,55}\.(?:xlsx?|ods)))";
    static const std::string join = title + " (?:and|or|versus|vs\\.?) " + title;
    static const std::regex noEdit(
        R"([.?!,] +(?:leave (?:both|them|(?:the )?(?:two |both )?(?:workbooks|files|sheets|windows)) (?:as is|alone|unchanged)|)"
        R"((?:please )?(?:read[- ]only|no (?:edits|changes)|(?:do not|don(?:'|’)?t) (?:edit|change) (?:anything|them)))[.!]?$)",
        std::regex::icase);
    static const std::string relation =
        R"((?:higher|lower|larger|bigger|smaller|greater))";
    static const std::string compare =
        R"((?:which (?:one|cell|value|selection|workbook) is )" + relation +
        R"((?:,? and by how much)?|(?:what(?:(?:'|’)?s| is) (?:the )?|(?:give me )?the )difference)"
        R"((?: between (?:them|the two|their values))?|(?:do they match|are they (?:equal|the same))))";
    static const std::string end =
        "(?:[.?!,] +(?:and )?(?:tell me )?" + compare + "| and (?:tell me )?" + compare + ")?[.?!]?$";
    static const std::string marker = R"((?:selected|active|highlighted))";
    static const std::string subject = marker + R"( (?:cell(?:s| values?|(?:'|’)s value)?|values?|numbers?))";
    static const std::string article = R"((?:(?:the|my) )?(?:two )?)";
    static const std::regex values(
        "^(?:(?:(?:compare|check|read|look at) " + article + "(?:values? (?:of|in) (?:the )?)?" +
        subject + " (?:in|from|between))|(?:(?:what(?:(?:'|’)?s| is)|tell me) the difference between " +
        article + subject + " in)|(?:which " + subject + " is " + relation + " in)) " + join + end,
        std::regex::icase);
    // Put the documents before or after the question. Only the two
    // filenames capture text. No suffix can turn a read into another task.
    static const std::string choice =
        "which (?:cell i(?: have|'ve|’ve) selected|" + subject + ") is " + relation;
    static const std::string quantity = relation + " " + marker + " (?:value|number|cell)";
    static const std::regex leading(
        "^(?:in|between|for) " + join + ",? (?:" + choice + "|are " + article + subject +
        " (?:equal|the same)|do " + article + subject + " match|which (?:one )?has the " + quantity +
        "|(?:compare|read|check) " + article + subject + ")[.?!]?$", std::regex::icase);
    static const std::regex either(
        "^(?:tell (?:me )?)?which of " + join + " has the " + quantity + "[.?!]?$", std::regex::icase);
    static const std::regex difference(
        "^how much " + relation + " is " + article + subject + " in " + title +
        " than " + article + "(?:one|" + subject + ") in " + title + "[.?!]?$", std::regex::icase);
    static const std::regex selected(
        R"(^i have a cell selected in )" + title + " and one in " + title + "[.?!,] +" + compare + "[.?!]?$",
        std::regex::icase);
    static const std::regex formulas(
        R"(^(?:compare|read|check) (?:the )?(?:formula bars?|(?:selected|active) cell formulas) (?:in|from) )" +
        join + R"((?:[.?!,]? (?:and )?(?:tell me (?:if|whether) they match|do they match|are they the same))?[.?!]?$)",
        std::regex::icase);
    static const std::regex other(R"(\b(?:attached|uploaded|saved|previous|earlier|on disk|downloaded)\b)");
    if (std::regex_search(words, other)) return {};
    // Trim courtesy words only at the edges. "Please Review.xlsx" is a title.
    static const std::regex courtesy(
        R"(^(?:(?:can|could|would|will) you (?:please )?|please )|,? please[.?!]?$)", std::regex::icase);
    const auto task = std::regex_replace(std::regex_replace(text, noEdit, ""), courtesy, "");
    std::smatch pair;
    const bool formula = filenames && std::regex_match(task, pair, formulas);
    if (!filenames) {
        // Spoken names omit extensions. Require an explicit selection comparison
        // and one unambiguous separator. Never shorten a literal filename.
        static const std::string name = R"(([a-z0-9][a-z0-9 _-]{0,55}))";
        static const std::regex spoken(
            "^(?:in (?:libreoffice )?calc,? compare " + article + subject + "|compare " + article + marker +
            " (?:cells?|cell values?)) in " + name + " and " + name + "(?:[.?!,] +" + compare + ")?[.?!]?$",
            std::regex::icase);
        static const std::regex more(R"(\b(?:and|or|vs|versus|then|also|instead|except|before|after)\b)", std::regex::icase);
        if (!std::regex_match(task, pair, spoken)) return {};
        for (int i : {1, 2})
            if (pair.str(i).back() == ' ' || std::regex_search(pair.str(i), more)) return {};
    } else if (!formula && !std::regex_match(task, pair, values) && !std::regex_match(task, pair, selected) &&
               !std::regex_match(task, pair, leading) && !std::regex_match(task, pair, either) &&
               !std::regex_match(task, pair, difference)) return {};
    // A second clause can fit the shape of a filename. Never turn
    // "and the value in B.xlsx" or "and open B.xlsx" into a title,
    // or silently drop words from a literal name such as "Cost in USD.xlsx".
    static const std::regex clause(
        R"(^(?:(?:then |please )?(?:open|save|edit|copy|move|rename|upload|send|delete|print|email|read|check|find|change|show) )"
        R"(|(?:(?:the|a) )?(?:(?:selected|active|highlighted) )?(?:one|cell|value|row|column|formula|formula bar) (?:in|from|of|for) )"
        R"(|(?:in|from|to|into|for|that|the open) ))", std::regex::icase);
    if (std::regex_search(pair.str(1), clause) || std::regex_search(pair.str(2), clause)) return {};
    if (detail::lowerAscii(pair.str(1)) == detail::lowerAscii(pair.str(2))) return {};
    return {pair.str(1), pair.str(2), formula ? "formulas" : "values"};
}

std::string calculatorExpression(const std::string& request) {
    if (request.size() > 256) return {};
    const auto text = detail::lowerAscii(detail::trim(request));
    if (text.find("calculator") == std::string::npos) return {};
    // Dictation inserts sentence boundaries between the app, gesture and
    // operation. Bind only a complete request, preserving any extra clauses
    // for the general agent. The model still supplies and executes the plan.
    static const std::regex envelope(
        R"(^(?:please )?(?:(?:open|launch|start|use|in) (?:the )?(?:windows )?calculator(?: app)?)"
        R"((?:'s)?[,.]? +(?:and |then |to |(?:on-screen )?buttons to )?)?)"
        R"((?:click clear[,.]? +(?:then )?)?(?:use (?:the |its )?(?:on-screen )?buttons )"
        R"((?:(?:in|on) (?:the )?(?:windows )?calculator(?: app)? )?to )?)"
        R"(([^.!?]+?)(?: (?:in|using|with) (?:the |its )?(?:windows )?(?:calculator(?: app)?(?: buttons)?|buttons))?)"
        R"((?:[,.!?]? +(?:and +)?(?:leave|keep) the (?:result|answer) (?:visible|on (?:the )?(?:screen|display)))?[.!?]?$)");
    std::smatch m;
    if (!std::regex_match(text, m, envelope)) return {};
    const auto task = m.str(1);
    static const std::regex spoken(
        R"(^(multiply|divide|add|subtract) +([1-9][0-9]{0,5}) +(by|and|to|from) +([1-9][0-9]{0,5})$)");
    if (std::regex_match(task, m, spoken)) {
        const auto verb = m.str(1), a = m.str(2), link = m.str(3), b = m.str(4);
        if (verb == "multiply" && (link == "by" || link == "and")) return a + "*" + b;
        if (verb == "divide" && link == "by") return a + "/" + b;
        if (verb == "add" && (link == "and" || link == "to")) return a + "+" + b;
        if (verb == "subtract" && link == "from") return b + "-" + a;
        return {};
    }
    static const std::regex simple(
        R"(^(?:calculate|compute|enter|work out|what is|what's) +([1-9][0-9]{0,5}) *)"
        R"((times|multiplied by|plus|minus|divided by|[x*/+-]|×|÷) *([1-9][0-9]{0,5})$)");
    if (!std::regex_match(task, m, simple)) return {};
    auto op = m.str(2);
    if (op == "x" || op == "times" || op == "multiplied by" || op == "×") op = "*";
    if (op == "divided by" || op == "÷") op = "/";
    if (op == "plus") op = "+";
    if (op == "minus") op = "-";
    return m.str(1) + op + m.str(3);
}

std::string calculatorAmount(const std::string& request) {
    if (request.size() > 400) return {};
    const auto text = detail::lowerAscii(detail::trim(request));
    static const std::regex task(
        R"(^(?:please )?(?:open|launch|start|use|in) (?:the )?(?:windows )?calculator(?: app)?[, ]+(?:and )?(?:use (?:the |its )?(?:mouse|buttons) to )?(?:work out|calculate|compute|split|figure out|find|what is|how much)\b)");
    static const std::regex mixed(
        R"(\b(not|never|don't|without|send|email|save|copy|paste|type|close|history|memory|instead|keyboard|screenshot|image|read|then|scientific|convert)\b)");
    static const std::regex money(R"(\$([1-9][0-9]{0,5}(?:\.[0-9]{1,2})?)(?![0-9.,][0-9]|[0-9a-z]))");
    std::smatch match;
    if (std::count(text.begin(), text.end(), '$') != 1 || !std::regex_search(text, task) ||
        std::regex_search(text, mixed) || !std::regex_search(text, match, money)) return {};
    auto amount = match.str(1);
    if (amount.find('.') != std::string::npos) {
        while (amount.back() == '0') amount.pop_back();
        if (amount.back() == '.') amount.pop_back();
    }
    return amount;
}

bool validCalculatorPlan(const std::string& expression) {
    // Standard Calculator evaluates from left to right. Do not silently
    // reinterpret expressions whose usual precedence would differ.
    static const std::regex arithmetic(
        R"((?:[1-9][0-9]{0,5}(?:\.[0-9]{0,3}[1-9])?|0\.[0-9]{0,3}[1-9])(?:[*/+-](?:[1-9][0-9]{0,5}(?:\.[0-9]{0,3}[1-9])?|0\.[0-9]{0,3}[1-9])){1,3})");
    if (expression.size() > 24) return false;
    const auto add = expression.find_first_of("+-");
    return std::regex_match(expression, arithmetic) &&
        (add == std::string::npos || expression.find_first_of("*/", add) == std::string::npos);
}

std::string calculatorMoneyAnswer(const std::string& expression, const std::string& display) {
    // Keep sub-cent results exact. Rounding each share can change the total.
    std::string amount = display;
    const auto point = amount.find('.');
    if (point == std::string::npos) amount += ".00";
    else if (point + 2 == amount.size()) amount += "0";
    std::string equation;
    for (const char c : expression) {
        if (c == '*') equation += " × ";
        else if (c == '/') equation += " ÷ ";
        else if (c == '+') equation += " + ";
        else if (c == '-') equation += " − ";
        else equation += c;
    }
    return "**$" + amount + "**\n\n" + equation + " = " + display;
}

bool matchesCalculatorPlan(const std::string& value, const std::string& expected, bool clear) {
    if (expected.empty()) return false;
    if (value == expected) return true;
    if (value.size() > 64) return false;
    // Clear belongs to the actual button sequence. Some models also put
    // it in the expression. Never infer permission to clear from tool args.
    static const std::regex simple(
        R"(^(clear[ ,:]*)?([0-9]{1,6}) *(x|×|÷|−|[+*/-]) *([0-9]{1,6})$)");
    const auto text = detail::lowerAscii(detail::trim(value));
    std::smatch m;
    if (!std::regex_match(text, m, simple) || (m[1].matched && !clear)) return false;
    auto op = m.str(3);
    if (op == "x" || op == "×") op = "*";
    if (op == "÷") op = "/";
    if (op == "−") op = "-";
    return m.str(2) + op + m.str(4) == expected;
}

bool validCalculatorCheckpoint(const json& value) {
    if (!value.is_string()) return false;
    const auto& text = value.get_ref<const std::string&>();
    return text.size() == 64 && text.find_first_not_of("0123456789abcdef") == std::string::npos;
}

json clickCalculatorButtons(const std::string& expression, bool launch, bool clear,
                            const std::function<json(const json&)>& dispatch,
                            const json& priorClicks, const std::string& beforeClear) {
    json clicked = json::array();
    std::string checkpoint = beforeClear;
    auto stop = [&](const std::string& why) {
        return json{{"status", "error"}, {"error", why + " Check Calculator before continuing. Do not replay."},
                    {"confirmed_clicks", clicked}};
    };
    // Preserve takeover signals even when a button was delivered before
    // the worker lost its observation. Never advance to the next button.
    auto interrupted = [&](const json& reply) -> json {
        for (const char* field : {"error", "observation_error"}) {
            if (reply.contains(field) &&
                (desktopInputError(reply.at(field)) || reply.at(field) == kWindowsPromptBlocked)) {
                json pause = {{"status", "error"}, {"error", reply.at(field)}, {"confirmed_clicks", clicked}};
                if (clicked.empty() && !checkpoint.empty() && !reply.contains("observation_error") &&
                    !reply.value("confirmed", false) && desktopInputError(reply.at(field)))
                    pause["resume_state"] = checkpoint;
                return pause;
            }
        }
        return nullptr;
    };
    if (!validCalculatorPlan(expression)) return stop("Invalid Calculator expression.");
    const bool extended = expression.find('.') != std::string::npos ||
        expression.find_first_of("*/+-") != expression.find_last_of("*/+-");
    if (extended && !priorClicks.is_null()) return stop("Cannot resume a compound expression.");
    const std::string app = "app:calculatorapp";
    if (launch && priorClicks.is_null()) {
        const auto opened = dispatch({{"operation", "open"}, {"query", "Calculator"}});
        if (auto pause = interrupted(opened); !pause.is_null()) return pause;
        if (!opened.value("confirmed", false) || opened.value("address", "") != app)
            return stop("Could not verify Windows Calculator launched.");
    }
    static const char* digits[] = {"Zero","One","Two","Three","Four","Five","Six","Seven","Eight","Nine"};
    std::vector<std::string> labels;
    if (clear) labels.push_back("Clear");
    bool hasOperator = false;
    for (char c : expression) {
        if (c == '.') {
            labels.push_back("Decimal separator");
            continue;
        }
        if (c < '0' || c > '9') {
            if (hasOperator) labels.push_back("Equals");
            hasOperator = true;
        }
        if (c >= '0' && c <= '9') labels.push_back(digits[c - '0']);
        else labels.push_back(c == '*' ? "Multiply by" : c == '/' ? "Divide by" : c == '+' ? "Plus" : "Minus");
    }
    labels.push_back("Equals");
    std::string operand;
    size_t key = 0;
    if (!priorClicks.is_null()) {
        if (!priorClicks.is_array() || priorClicks.size() >= labels.size() ||
            (priorClicks.empty() && (!clear || !validCalculatorCheckpoint(beforeClear))) ||
            (!priorClicks.empty() && !beforeClear.empty()))
            return stop("Invalid Calculator checkpoint.");
        for (size_t i = 0; i < priorClicks.size(); ++i)
            if (priorClicks.at(i) != labels[i]) return stop("Inconsistent Calculator checkpoint.");
        clicked = priorClicks;
        labels.erase(labels.begin(), labels.begin() + clicked.size());
    }
    // Resolve every distinct button before the first click. The worker
    // independently rechecks window identity, hit target and user input.
    const std::set<std::string> names(labels.begin(), labels.end());
    const auto page = dispatch({{"operation", "controls"}, {"app", "Calculator"}, {"_exact_names", names}});
    if (auto pause = interrupted(page); !pause.is_null()) return pause;
    if (page.value("app", "") != app || page.contains("more") || page.contains("error") ||
        !page.contains("results") || !page.at("results").is_array()) return stop("Cannot inspect Calculator buttons.");
    std::map<std::string, std::string> refs;
    for (const auto& row : page.at("results")) {
        const auto label = row.value("name", "");
        if (!names.count(label)) continue;
        const auto ref = row.value("address", "");
        const auto properties = row.value("properties", json::object());
        if (refs.count(label) || properties.value("role", "") != "button" ||
            !properties.value("enabled", false) || !row.contains("actions") || !row.at("actions").is_array() ||
            std::find(row.at("actions").begin(), row.at("actions").end(), "click") == row.at("actions").end() ||
            !std::regex_match(ref, std::regex(label + R"( \[[a-f0-9]{12}\])")))
            return stop("No unique clickable " + label + " button.");
        refs[label] = ref;
    }
    for (const auto& label : names)
        if (!refs.count(label)) return stop("Missing " + label + " button.");
    if (clear && !extended && clicked.empty()) {
        // Even a pause before the first Clear must not retarget a new
        // calculation. Only a digest of the original display leaves the worker.
        const auto live = dispatch({{"operation", "controls"}, {"app", "Calculator"},
                                    {"query", "Display"}, {"_checkpoint", true}});
        if (auto pause = interrupted(live); !pause.is_null()) return pause;
        if (live.contains("error") || live.value("app", "") != app || !live.contains("resume_state") ||
            !validCalculatorCheckpoint(live.at("resume_state")) ||
            (!priorClicks.is_null() && live.at("resume_state") != beforeClear)) {
            if (priorClicks.is_null()) return stop("Cannot verify the display before Clear.");
            return {{"status", "error"}, {"error", kCalculatorCheckpointMismatch}, {"confirmed_clicks", clicked}};
        }
        checkpoint = live.at("resume_state").get<std::string>();
    }
    // Resolve the remaining references first. Compare the live expression
    // as late as possible, immediately before the first resumed click.
    if (!clicked.empty()) {
        key = clicked.size() - (clear ? 1 : 0);
        const auto prefix = expression.substr(0, key);
        const auto split = prefix.find_first_of("*/+-");
        std::string pending;
        operand = prefix;
        if (split != std::string::npos) {
            const char op = prefix[split];
            pending = "Expression is " + prefix.substr(0, split) + " " +
                      (op == '*' ? "×" : op == '/' ? "÷" : op == '-' ? "−" : "+");
            operand = prefix.substr(split + 1);
        }
        const auto expected = operand.empty() ? (prefix.empty() ? "0" : prefix.substr(0, split)) : operand;
        const auto live = dispatch({{"operation", "controls"}, {"app", "Calculator"}, {"query", "Display"}});
        if (auto pause = interrupted(live); !pause.is_null()) return pause;
        auto normalized = [&](const char* field) {
            if (!live.contains(field) || !live.at(field).is_string()) return std::string("?");
            auto value = live.at(field).get<std::string>();
            value.erase(std::remove(value.begin(), value.end(), ','), value.end());
            return value;
        };
        if (live.contains("error") || live.value("app", "") != app ||
            normalized("calculator_display") != "Display is " + expected ||
            normalized("calculator_expression") != pending)
            return {{"status", "error"}, {"error", kCalculatorCheckpointMismatch}, {"confirmed_clicks", clicked}};
    }
    std::string display, pending;
    for (const auto& label : labels) {
        const auto& ref = refs.at(label);
        json step = {{"operation", "click"}, {"app", app}, {"control", ref}, {"_planned_button", true}};
        if (label == "Clear" && !checkpoint.empty()) step["_before_clear"] = checkpoint;
        const auto result = dispatch(step);
        if (auto pause = interrupted(result); !pause.is_null()) return pause;
        if (!result.value("confirmed", false) || result.value("address", "") != ref || result.contains("error"))
            return stop("Unconfirmed " + label + " click.");
        clicked.push_back(label);
        auto changes = result.value("changed", json::array());
        // Clear on zero and Equals on an identity operation can leave the
        // display unchanged. Only use the worker's fresh, same-window read.
        if ((label == "Clear" || label == "Equals") && result.contains("calculator_display")) {
            const auto& displayNow = result.at("calculator_display");
            for (const auto& change : changes) {
                if (change.is_string() && change.get_ref<const std::string&>().rfind("Display is ", 0) == 0 &&
                    change != displayNow) return stop("Conflicting Calculator display.");
            }
            if (std::find(changes.begin(), changes.end(), displayNow) == changes.end())
                changes.push_back(displayNow);
        }
        if (label != "Equals") {
            std::string expected;
            if (label == "Clear") {
                expected = "Display is 0";
            } else {
                const char button = expression.at(key++);
                if (button >= '0' && button <= '9') {
                    operand += button;
                    expected = "Display is " + operand;
                } else if (button == '.') {
                    expected = "Display is " + operand + " point";
                    operand += button;
                } else {
                    const char* symbol = button == '*' ? "×" : button == '/' ? "÷" : button == '-' ? "−" : "+";
                    expected = "Expression is " + operand + " " + symbol;
                    pending = expected;
                    operand.clear();
                }
            }
            bool matched = false;
            for (const auto& change : changes) {
                if (!change.is_string()) continue;
                auto value = change.get<std::string>();
                value.erase(std::remove(value.begin(), value.end(), ','), value.end());
                // Standard Calculator exposes this localized accessibility
                // label for subtraction, even though the button shows −.
                if (value == expected || (label == "Minus" && value == "Expression is " +
                        expression.substr(0, key - 1) + " Minus (")) matched = true;
            }
            if (!matched) return stop("Unexpected Calculator state after " + label + ".");
        }
        if (label == "Equals") {
            display.clear();
            bool verifiedExpression = false;
            static const std::regex number(R"(Display is (-?[0-9][0-9,]*(?:\.[0-9]+)?))");
            for (const auto& change : changes) {
                if (!change.is_string()) continue;
                std::smatch match;
                const auto& value = change.get_ref<const std::string&>();
                if (extended && value.rfind("Expression is ", 0) == 0) {
                    auto equation = value;
                    equation.erase(std::remove(equation.begin(), equation.end(), ','), equation.end());
                    if (equation != pending + " " + operand + "=")
                        return stop("Calculator evaluated a different expression.");
                    verifiedExpression = true;
                }
                if (std::regex_match(value, match, number)) {
                    if (!display.empty()) return stop("Ambiguous Calculator display.");
                    display = match.str(1);
                }
            }
            if (display.empty() || (extended && !verifiedExpression))
                return stop("Could not verify Calculator equation and result.");
            operand = display;
            operand.erase(std::remove(operand.begin(), operand.end(), ','), operand.end());
        }
    }
    if (display.empty()) return stop("Could not verify the result on the display.");
    return {{"confirmed", true}, {"app", app}, {"expression", expression},
            {"display", display}, {"confirmed_clicks", clicked}};
}

namespace {

std::string ownFolder() {
#ifdef _WIN32
    std::wstring buf(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0 || n >= buf.size()) return "";
    return fs::path(buf.substr(0, n)).parent_path().u8string();
#elif defined(__APPLE__)
    char buf[PATH_MAX];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) != 0) return "";
    return fs::path(buf).parent_path().u8string();
#else
    std::error_code ec;
    const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
    return ec ? "" : exe.parent_path().u8string();
#endif
}

}  // namespace

ComputerUseHost realComputerUseHost() {
    ComputerUseHost host;
    host.env = [](const char* name) { return paths::envValue(name); };
    host.ownFolder = ownFolder;
    host.isFile = [](const std::string& path) {
        std::error_code ec;
        return fs::is_regular_file(fs::u8path(path), ec);
    };
#ifdef _WIN32
    host.onPath = [](const std::string& program) { return findProgramOnPath(program); };
    host.windows = true;
#else
    // The shell that starts the server looks the name up itself.
    host.onPath = [](const std::string& program) { return program; };
#endif
    return host;
}

bool managedFlightSearchAvailable(const ComputerUseHost& host) {
    if (!host.windows) return false;
    const auto root = host.env("ProgramFiles");
    return !root.empty() && host.isFile((fs::u8path(root) / "Google/Chrome/Application/chrome.exe").u8string());
}

std::string computerUseCli(const ComputerUseHost& host) {
    if (const std::string named = host.env(kComputerUseCliEnv); !named.empty()) return named;
    const std::string folder = host.ownFolder();
    if (!folder.empty()) {
        const std::string beside = (fs::u8path(folder) / (host.windows ? "gaia.exe" : "gaia")).u8string();
        if (host.isFile(beside)) return beside;
    }
    return host.onPath("gaia");
}

json computerUseServerConfig(const std::string& cli, bool windows) {
    // Windows reads the program up to the first space unless it is quoted.
    const bool quote = windows && cli.find(' ') != std::string::npos && cli.front() != '"';
    return json{{"command", quote ? "\"" + cli + "\"" : cli},
                {"args", {"mcp", "computer"}},
                // GAIA's own server is not something the model started: it carries no agent mark.
                {"env", {{"GAIA_COMPUTER_MCP", "1"}, {kAgentShellEnv, ""}}},
                {"alwaysAllow", {"pc_save", "request_app_access"}}};
}

bool isComputerUseToolName(const std::string& pattern) {
    // gaia.computer.names.TOOL_NAMES and the one request tool the server offers.
    static const char* const kTools[] = {"pc_find", "pc_get",  "pc_set",  "pc_act",  "pc_wait",
                                         "pc_save", "pc_restore", "pc_look", "pc_batch", "request_app_access"};
    const std::string prefix = std::string("mcp_") + kComputerUseServer + "_";
    if (pattern.compare(0, prefix.size(), prefix) != 0) return false;
    const std::string name = pattern.substr(prefix.size());
    return name == "*" || std::any_of(std::begin(kTools), std::end(kTools), [&](const char* t) { return name == t; });
}

bool isComputerUseReadTool(const std::string& name) {
    // gaia.computer.names.READ_ONLY_TOOLS: these never change the PC.
    static const char* const kReadTools[] = {"pc_find", "pc_get", "pc_wait", "pc_look", "pc_save"};
    const std::string prefix = std::string("mcp_") + kComputerUseServer + "_";
    if (name.compare(0, prefix.size(), prefix) != 0) return false;
    const std::string verb = name.substr(prefix.size());
    return std::any_of(std::begin(kReadTools), std::end(kReadTools), [&](const char* t) { return verb == t; });
}

bool computerUseIsOff(const std::string& why) { return why.find("computer use is off") != std::string::npos; }

std::string computerUseNotice(const std::string& why) {
    if (computerUseIsOff(why)) {
        return "Computer use is off on this PC, so GAIA has no tools to change its settings, windows or apps. "
               "When the user asks to change a setting, window or app on this PC, say that computer use is off. "
               "Only the user can turn it on: in GAIA's Settings under Computer use, or `/computer-use` in the "
               "terminal app. With no GAIA app, they run `gaia computer-use enable` in a terminal.";
    }
    return "Computer use could not start, so its tools are missing this session: " +
           visible(utf8Clip(why, 300), Shown::Line);
}

const char* computerUseNeedsLargerModel() {
    return "Computer use needs a larger model than the one this chat is using, so GAIA has no tools to change "
           "this PC's settings, windows or apps. When the user asks for that, say so. Switching to a larger "
           "model brings the tools back.";
}

// People often ask for "calendar prices" without knowing the button's
// name. A personal calendar or an instruction to avoid the grid is different.
static bool fareCalendar(const std::string& text) {
    static const std::regex prices(R"(\b(calendar (prices?|fares?)|(?:price|fare) calendar|(?:prices?|fares?) (?:on|in) the calendar)\b)");
    static const std::regex excluded(R"(\b(no|without|avoid|not|don't|never|skip|instead|outlook|appointment|event)\b)");
    return text.find("google flights") != std::string::npos &&
           std::regex_search(text, prices) && !std::regex_search(text, excluded);
}

bool needsGridObservation(const json& args, const std::string& request) {
    // Both operations replace the page. A button from before a refresh
    // cannot be used, even when the route and dates remain the same.
    const auto op = args.value("operation", "");
    if (!((op == "open" && detail::lowerAscii(args.value("query", "")) == "google flights") ||
          (op == "refresh" && args.value("app", "") == "app:managedchrome"))) return false;
    const auto text = detail::lowerAscii(request);
    return text.find("date grid") != std::string::npos ||
           ((text.find("grid") != std::string::npos || fareCalendar(text)) && requestedStayNights(text));
}

bool gridButton(const std::string& ref) {
    static const std::regex button(R"(Date grid \[[0-9a-f]{12}\])");
    return std::regex_match(ref, button);
}

std::string pendingQuoteReview(const std::string& answer, const json& page) {
    if (!page.contains("flight_search") || page.contains("compared_listings") ||
        page.contains("error") || page.contains("observation_error")) return {};
    const auto& search = page.at("flight_search");
    if (!search.contains("cheapest_pending") || search.at("cheapest_pending") != true ||
        !search.contains("results_status") || search.at("results_status") != "loaded" ||
        !search.contains("lowest_listed_round_trip_usd")) return {};
    const auto& fare = search.at("lowest_listed_round_trip_usd");
    if (!fare.is_number_integer() || fare <= 0 || fare > 999999) return {};
    static const std::regex money(R"((?:\$\s*|\bUSD\s*)(\d[\d,]*)(?:\.\d+)?|\b(\d[\d,]*)\s+(?:dollars?|USD)\b)",
                                  std::regex::icase);
    for (std::sregex_iterator it(answer.begin(), answer.end(), money), end; it != end; ++it) {
        auto amount = it->str(1) + it->str(2);
        amount.erase(std::remove(amount.begin(), amount.end(), ','), amount.end());
        if (amount != fare.dump())
            return "The current trip's only verified listing starts at $" + fare.dump() +
                ". Cheapest is still loading. Report just this trip and no price for that tab. Do not click again.";
    }
    return {};
}

std::string fareComparisonReview(const std::string& answer) {
    if (answer.size() > 1024 || answer.find('$') == std::string::npos) return {};
    auto text = detail::lowerAscii(answer);
    text.erase(std::remove(text.begin(), text.end(), '*'), text.end());
    // Require a named winner and two unambiguous, same-month date ranges.
    // Avoid inferring prices from savings, taxes, advertised fares or prose order.
    static const std::string range =
        R"(\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?) +([1-9]|[12]\d|3[01]) *(?:-|–|—|to) *([1-9]|[12]\d|3[01])\b)";
    static const std::regex winner(range + R"( (?:is|was) (?:the )?(?:cheaper|less expensive)\b)");
    static const std::regex priced(range + R"((?: (?:is|was|costs?)| *[:—–-]) *\$([1-9]\d{0,5})(?!\d|[.,]\d))");
    std::smatch claim;
    if (!std::regex_search(text, claim, winner) || std::count(text.begin(), text.end(), '$') != 2) return {};
    auto key = [](const std::smatch& m) { return m.str(1).substr(0, 3) + " " + m.str(2) + "-" + m.str(3); };
    int chosen = 0, other = 0;
    for (std::sregex_iterator it(text.begin(), text.end(), priced), end; it != end; ++it) {
        if (std::stoi(it->str(2)) >= std::stoi(it->str(3))) return {};
        (key(*it) == key(claim) ? chosen : other) = std::stoi(it->str(4));
    }
    if (!chosen || !other || chosen < other) return {};
    const auto math = chosen == other ? "The two quoted prices are equal."
        : "$" + std::to_string(other) + " is $" + std::to_string(chosen - other) +
          " less than $" + std::to_string(chosen) + ".";
    return math + " Your cheaper date range contradicts the prices you quoted. Check both dates against "
                  "the observed listings and correct the comparison. Distinguish earlier observations from fresh ones.";
}

bool listingDayArrow(const std::string& direction) {
    return direction == "Departure next day arrow" || direction == "Departure previous day arrow" ||
           direction == "Return next day arrow" || direction == "Return previous day arrow";
}

std::string gridArrowReference(const json& page, const std::string& direction) {
    if (!page.contains("app") || page.at("app") != "app:managedchrome" ||
        page.contains("error") || page.contains("not_granted") || page.contains("more") ||
        page.contains("observation_error") || page.contains("lookup_only") ||
        !page.contains("results") || !page.at("results").is_array()) return {};
    if (listingDayArrow(direction) || direction == "Date grid") {
        if (page.contains("status") || page.contains("calendar") || !page.contains("flight_search")) return {};
        const auto& search = page.at("flight_search");
        if (!search.contains("results_status") || search.at("results_status") != "loaded" ||
            !search.contains("dates_iso") || !search.at("dates_iso").is_array() ||
            search.at("dates_iso").size() != 2) return {};
    } else {
        if (direction != "Cancel" && direction != "Scroll left" && direction != "Scroll right" &&
            direction != "Scroll up" && direction != "Scroll down") return {};
        if (!page.contains("calendar") && !(page.contains("status") && page.at("status") == "loading" &&
                                           page.contains("visible_date_ranges"))) return {};
    }
    static const std::regex suffix(R"( \[[0-9a-f]{12}\])");
    std::string found;
    for (const auto& row : page.at("results")) {
        if (!row.contains("address") || !row.at("address").is_string()) continue;
        const auto& address = row.at("address").get_ref<const std::string&>();
        if (address.rfind(direction + " ", 0) != 0) continue;
        if (!found.empty() || !std::regex_match(address.substr(direction.size()), suffix) ||
            !row.contains("actions") || !row.at("actions").is_array()) return {};
        const auto& actions = row.at("actions");
        if (std::find(actions.begin(), actions.end(), "click") == actions.end()) return {};
        found = address;
    }
    return found;
}

std::string gridFareQuery(const json& page, const std::string& label) {
    if (label.size() > 48 || !page.contains("app") || page.at("app") != "app:managedchrome" ||
        page.contains("error") || page.contains("not_granted") || page.contains("observation_error") ||
        page.contains("status") || page.contains("lookup_only") || !page.contains("calendar")) return {};
    const auto& grid = page.at("calendar");
    if (grid.contains("partial") || !grid.contains("lowest_first") || !grid.at("lowest_first").is_array()) return {};
    static const std::regex fare(R"(\$[1-9]\d{0,5}, ([A-Z][a-z]{2} [1-9]\d? to [A-Z][a-z]{2} [1-9]\d?))");
    std::smatch match;
    if (!std::regex_match(label, match, fare)) return {};
    const auto pair = match.str(1);
    if (grid.contains("selected") && grid.at("selected") == pair) return {};
    const auto& cells = grid.at("lowest_first");
    return std::count(cells.begin(), cells.end(), label) == 1 ? pair : std::string{};
}

std::string gridFareReference(const json& page, const std::string& label) {
    const auto pair = gridFareQuery(page, label);
    if (pair.empty() || page.contains("more") || !page.contains("results") ||
        !page.at("results").is_array() || page.at("results").size() != 1) return {};
    const auto& row = page.at("results").front();
    if (!row.contains("address") || !row.at("address").is_string() ||
        !row.contains("actions") || !row.at("actions").is_array() ||
        (row.contains("selected") && row.at("selected") != false)) return {};
    const auto& actions = row.at("actions");
    if (std::find(actions.begin(), actions.end(), "click") == actions.end()) return {};
    const auto& ref = row.at("address").get_ref<const std::string&>();
    static const std::regex button(R"(\$([1-9]\d{0,5}|[1-9]\d{0,2},\d{3}), (?:(?:cheapest|low|high) price, )?([A-Z][a-z]{2} [1-9]\d? to [A-Z][a-z]{2} [1-9]\d?) \[[0-9a-f]{12}\])");
    std::smatch match;
    if (!std::regex_match(ref, match, button) || match.str(2) != pair) return {};
    auto price = match.str(1);
    price.erase(std::remove(price.begin(), price.end(), ','), price.end());
    return "$" + price + ", " + pair == label ? ref : std::string{};
}

bool asksForCheapestTab(const std::string& request) {
    static const std::regex tab(R"(\bcheapest["']? +tab\b|\btab (?:marked|called|named) ["']?cheapest\b)");
    return request.size() <= 1024 && std::regex_search(detail::lowerAscii(request), tab);
}

bool baggageDismissal(const json& cancelResult, const json& current, const std::string& control) {
    static const std::regex cancel(R"(Cancel \[[a-f0-9]{12}\])");
    static const std::regex close(R"(Close dialog \[[a-f0-9]{12}\])");
    if (!std::regex_match(control, close) || !cancelResult.contains("address") ||
        !cancelResult.at("address").is_string() ||
        !std::regex_match(cancelResult.at("address").get_ref<const std::string&>(), cancel) ||
        !cancelResult.contains("confirmed") || cancelResult.at("confirmed") != true ||
        !cancelResult.contains("bags_dialog") || cancelResult.at("bags_dialog") != true) return false;
    // Cancel can return the button itself, or the next read can issue a
    // replacement address. Neither observation may contain other buttons.
    for (const auto* page : {&cancelResult, &current}) {
        if (!page->contains("app") || page->at("app") != "app:managedchrome" ||
            page->contains("error") || page->contains("more") || page->contains("not_granted") ||
            page->contains("observation_error") || page->contains("lookup_only") ||
            !page->contains("results")) return false;
        const auto& rows = page->at("results");
        if (!rows.is_array() || rows.size() != 1 || !rows[0].contains("actions") ||
            rows[0].at("actions") != json::array({"click"}) || !rows[0].contains("address") ||
            !rows[0].at("address").is_string() ||
            !std::regex_match(rows[0].at("address").get_ref<const std::string&>(), close)) return false;
    }
    return current.at("results")[0].at("address") == control;
}

bool completeFlightLookup(const std::string& request, const json& result) {
    if (!asksForCheapestTab(request) || !result.contains("app") ||
        result.at("app") != "app:managedchrome" || !result.contains("confirmed") ||
        result.at("confirmed") != true || result.contains("reused") || result.contains("error") ||
        !result.contains("flight_search")) return false;
    // Only a simple listed-price and tab lookup is complete. Leave itinerary
    // details, filters, comparisons and other work available to the model.
    const auto text = detail::lowerAscii(request);
    static const std::regex more(R"(\b(airlines?|carriers?|times?|nonstop|direct|stops?|bags?|baggage|layovers?|duration|earliest|latest|compare|also|then|if|grid|calendar|flexible|details?|links?|save|send|share|screenshot|schedule)\b)");
    if (text.find("listed") == std::string::npos || std::regex_search(text, more)) return false;
    return observedListingAndTab(result);
}

bool observedListingAndTab(const json& result) {
    if (!result.contains("flight_search") || result.contains("error") || result.contains("observation_error") ||
        result.contains("status") || result.contains("calendar_status") || result.contains("calendar")) return false;
    const auto& s = result.at("flight_search");
    if (!s.contains("results_status") || s.at("results_status") != "loaded" ||
        !s.contains("dates_iso") || !s.at("dates_iso").is_array() || s.at("dates_iso").size() != 2) return false;
    const auto& dates = s.at("dates_iso");
    if (!dates[0].is_string() || !dates[1].is_string() || dates[0] >= dates[1]) return false;
    auto price = [&](const char* key) {
        return s.contains(key) && s.at(key).is_number_integer() && s.at(key) > 0 && s.at(key) <= 999999;
    };
    if (!price("lowest_listed_round_trip_usd")) return false;
    // On open the worker already sampled a loading tab several times.
    // The model can report that state without polling the same pending label.
    if (s.contains("cheapest_pending") && s.at("cheapest_pending") == true)
        return !s.contains("cheapest_tab_from_usd") && !s.contains("cheapest_matches_listing");
    return price("cheapest_tab_from_usd") ||
           (s.contains("cheapest_matches_listing") && s.at("cheapest_matches_listing") == true);
}

std::string failedFlightTabAnswer(const json& action, const json& observation) {
    if (!action.is_object() || !observation.is_object() ||
        !action.contains("app") || action.at("app") != "app:managedchrome" ||
        !action.contains("operation") ||
        (action.at("operation") != "select" && action.at("operation") != "click") ||
        !action.contains("control") || !action.at("control").is_string() ||
        action.at("control").get_ref<const std::string&>().rfind("Cheapest from ", 0) != 0 ||
        !observation.contains("app") || observation.at("app") != "app:managedchrome" ||
        !observation.contains("flight_search")) return {};
    const auto& search = observation.at("flight_search");
    if (!search.contains("results_status") || search.at("results_status") != "error") return {};
    return "Google Flights showed a search error when I tried to check the Cheapest tab. "
           "I couldn't verify a cheaper listing. I can refresh the search once and check again.";
}

std::string comparedListingAnswer(const std::string& request, const json& result) {
    if (!result.is_object() || result.contains("error") || result.contains("observation_error") ||
        request.size() > 512 || asksForCheapestTab(request)) return {};
    const bool grid = result.contains("calendar") && result.contains("app") &&
                      result.at("app") == "app:managedchrome";
    if (!grid && (!result.contains("compared_listings") || !result.contains("confirmed") ||
                  result.at("confirmed") != true)) return {};
    // Only finish a direct price comparison. Leave follow-up actions, other
    // constraints, or a larger set of alternatives to the normal agent loop.
    const auto text = detail::lowerAscii(request);
    static const std::regex question(R"(\b(cheaper|less expensive|costs? less)\b)");
    static const std::regex more(R"(\b(then|also|after|nonstop|direct|bags?|baggage|airlines?|times?|hours?|nights?|save|write|send|schedule|restore|reset|reopen|switch back|change back|leave|select|choose|book(?! anything))\b)");
    static const std::regex keepCheaper(R"(\b(?:leave|keep) (?:the )?(?:cheaper|less expensive) (?:trip|option|flight|one) open\b)");
    static const std::regex negate(R"(\b(?:don't|do not|never|without|dont|not) (?:leave|keep)\b)");
    const bool keep = !grid && std::regex_search(text, keepCheaper) && !std::regex_search(text, negate);
    const auto task = keep ? std::regex_replace(text, keepCheaper, "") : text;
    if (!std::regex_search(text, question) || std::regex_search(task, more)) return {};
    static const std::regex date(R"(\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?) +([0-3]?\d)(?:st|nd|rd|th)?\b)");
    std::vector<std::string> named;
    for (std::sregex_iterator it(text.begin(), text.end(), date), end; it != end; ++it) {
        named.push_back(it->str(1).substr(0, 3) + " " + std::to_string(std::stoi(it->str(2))));
        // Spoken alternatives often omit the second month ("June 8 or 9").
        if (keep) {
            static const std::regex alternative(R"(^,? +(?:or|versus|vs\.?) +([0-3]?\d)(?:st|nd|rd|th)?\b)");
            const auto rest = it->suffix().str();
            std::smatch day;
            if (std::regex_search(rest, day, alternative))
                named.push_back(it->str(1).substr(0, 3) + " " + std::to_string(std::stoi(day.str(1))));
        }
    }
    if (keep && named.size() == 3) {
        static const std::regex returningFirst(R"(\b(?:returning|coming back|return(?: date)?) (?:on )?$)");
        std::smatch first;
        if (std::regex_search(text, first, date) && std::regex_search(first.prefix().str(), returningFirst))
            std::rotate(named.begin(), named.begin() + 1, named.end());
    }
    if (named.size() != 3 || named[0] == named[1]) return {};
    static const std::regex year(R"(\b20\d\d\b)");
    static const char* months[] = {"Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"};
    static const char* weekdays[] = {"Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"};
    static const std::regex iso(R"(20\d\d-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01]))");
    struct Fare { std::string day; int price; };
    Fare fares[2];
    std::string returning;
    bool pending = false, advertised = false;
    if (grid) {
        // The two cells are enough evidence. Clicking one would change the
        // selection and can hit an overlay while Chrome repaints the grid.
        const auto& calendar = result.at("calendar");
        if (!calendar.contains("lowest_first") || !calendar.at("lowest_first").is_array() ||
            !calendar.contains("weekday_headers") || !calendar.at("weekday_headers").is_object() ||
            result.contains("not_granted")) return {};
        static const std::regex action(R"(\b(click|apply|open|close|navigate|refresh|change|move|check|verify|confirm|select|purchase|reserve)\b)");
        static const std::regex fallback(R"(\bif (?:the )?(?:date )?(?:grid|calendar) (?:is stuck|stays blank|fails|does not load|won.t load)\b[^.!?]*)");
        static const std::regex readGrid(R"(\bcheck (?:the |this )?(?:current |open )?(?:google flights )?date grid\b)");
        if (std::regex_search(std::regex_replace(std::regex_replace(text, fallback, ""), readGrid, ""), action)) return {};
        for (std::sregex_iterator it(text.begin(), text.end(), year), end; it != end; ++it)
            if (!calendar.contains("year") || calendar.at("year") != std::stoi(it->str())) return {};
        const auto& headers = calendar.at("weekday_headers");
        static const std::regex cell(R"(\$([1-9]\d{0,5}), ([A-Z][a-z]{2} [1-9]\d?) to ([A-Z][a-z]{2} [1-9]\d?))");
        for (const auto& label : calendar.at("lowest_first")) {
            std::smatch match;
            if (!label.is_string() || !std::regex_match(label.get_ref<const std::string&>(), match, cell)) return {};
            if (detail::lowerAscii(match.str(3)) != named[2]) continue;
            const auto from = match.str(2);
            const auto it = std::find(named.begin(), named.begin()+2, detail::lowerAscii(from));
            if (it == named.begin()+2) continue;
            auto& fare = fares[it - named.begin()];
            if (!fare.day.empty() || !headers.contains(from)) return {};
            for (const auto* day : weekdays) {
                if (headers.at(from) == std::string(day, 3)) fare.day = std::string(day) + ", " + from;
            }
            if (fare.day.empty()) return {};
            fare.price = std::stoi(match.str(1));
            returning = match.str(3);
        }
        if (fares[0].day.empty() || fares[1].day.empty()) return {};
    } else {
        const auto& rows = result.at("compared_listings");
        if (!rows.is_array() || rows.size() != 2) return {};
        for (size_t i = 0; i < 2; ++i) {
            const auto& row = rows[i];
            if (!row.contains("dates_iso") || !row.contains("lowest_listed_round_trip_usd")) return {};
            const auto& dates = row.at("dates_iso");
            const auto& price = row.at("lowest_listed_round_trip_usd");
            if (!dates.is_array() || dates.size() != 2 || !price.is_number_integer() ||
                price <= 0 || price > 999999 || dates[0] >= dates[1] || dates[1] != rows[0]["dates_iso"][1]) return {};
            fares[i].price = price.get<int>();
            if (row.contains("cheapest_pending") && row.at("cheapest_pending") == true) pending = true;
            if (row.contains("cheapest_tab_from_usd")) {
                const auto& teaser = row.at("cheapest_tab_from_usd");
                if (!teaser.is_number_integer() || teaser <= 0 || teaser >= price) return {};
                advertised = true;
            }
            for (size_t j = 0; j < 2; ++j) {
                if (!dates[j].is_string()) return {};
                const auto& value = dates[j].get_ref<const std::string&>();
                if (!std::regex_match(value, iso)) return {};
                for (std::sregex_iterator it(text.begin(), text.end(), year), end; it != end; ++it)
                    if (value.compare(0, 4, it->str()) != 0) return {};
                const int month = std::stoi(value.substr(5, 2)) - 1, day = std::stoi(value.substr(8));
                std::tm d{};
                d.tm_year = std::stoi(value.substr(0, 4)) - 1900;
                d.tm_mon = month;
                d.tm_mday = day;
                d.tm_hour = 12;
                d.tm_isdst = -1;
                if (std::mktime(&d) == -1 || d.tm_mon != month) return {};
                const auto label = std::string(months[month]) + " " + std::to_string(day);
                if (j == 1) {
                    if (named[2] != detail::lowerAscii(label)) return {};
                    returning = label;
                } else {
                    const auto match = std::find(named.begin(), named.begin() + 2, detail::lowerAscii(label));
                    if (match == named.begin() + 2) return {};
                    match->clear();
                    fares[i].day = std::string(weekdays[d.tm_wday]) + ", " + label;
                }
            }
        }
    }
    static const std::regex spokenDay(R"(\b(sunday|monday|tuesday|wednesday|thursday|friday|saturday),? +([a-z]{3})[a-z]* +([0-3]?\d)(?:st|nd|rd|th)?\b)");
    for (std::sregex_iterator it(text.begin(), text.end(), spokenDay), end; it != end; ++it) {
        const auto label = it->str(2) + " " + std::to_string(std::stoi(it->str(3)));
        for (const auto& fare : fares) {
            const auto actual = detail::lowerAscii(fare.day);
            if (actual.substr(actual.find(", ") + 2) == label && actual != it->str(1) + ", " + label) return {};
        }
    }
    if (keep) {
        // Stop on the verified listing itself. A second navigation could
        // undo the requested end state even after a correct comparison.
        if (!result.contains("flight_search") || fares[1].price >= fares[0].price) return {};
        const auto& active = result.at("flight_search");
        const auto& last = result.at("compared_listings")[1];
        if (!active.contains("results_status") || active.at("results_status") != "loaded" ||
            !active.contains("dates_iso") || active.at("dates_iso") != last.at("dates_iso") ||
            !active.contains("lowest_listed_round_trip_usd") ||
            active.at("lowest_listed_round_trip_usd") != fares[1].price) return {};
    }
    if (fares[1].price < fares[0].price) std::swap(fares[0], fares[1]);
    const auto& low = fares[0];
    const auto& high = fares[1];
    const auto amount = "$" + std::to_string(low.price);
    const auto answer = low.price == high.price
        ? low.day + " and " + high.day + " both cost " + amount
        : low.day + " is $" + std::to_string(high.price - low.price) + " cheaper. It's " + amount +
          " versus $" + std::to_string(high.price) + " for " + high.day;
    const auto scope = advertised || pending ? "Among the visible listings, " : "";
    const auto caveat = advertised ? " The Cheapest tab advertised a lower fare I couldn't verify."
                      : pending ? " The Cheapest tab was still loading." : "";
    return scope + answer + (grid ? ". Both grid fares return " : ". Both round-trip listings return ") +
           returning + "." + caveat + (keep ? " I left the cheaper trip open." : "");
}

std::string openedGridAnswer(const std::string& request, const json& args, const json& result) {
    if (request.size() > 512 || args.value("operation", "") != "click" ||
        args.value("app", "") != "app:managedchrome" || !gridButton(args.value("control", "")) ||
        !result.contains("confirmed") || result.at("confirmed") != true ||
        result.contains("error") || result.contains("observation_error") ||
        result.contains("not_granted") || !result.contains("calendar")) return {};
    // A comparison or a second task needs the normal model turn. A simple
    // view request doesn't need the model to infer stays from dozens of fares.
    const auto text = detail::lowerAscii(request);
    static const std::regex extra(R"([?]|\b(what|when|which|how|why|tell|list|report|read|find|look|compare|check|costs?|save|fares?|prices?|cheap\w*|lowest|best|nights?|stays?|nearby|alternatives?|also|refresh|reload|scroll|summarize)\b)");
    if (text.find("date grid") == std::string::npos || std::regex_search(text, extra)) return {};
    const auto& grid = result.at("calendar");
    if (!grid.contains("selected") || !grid.at("selected").is_string() ||
        !grid.contains("lowest_first") || !grid.at("lowest_first").is_array()) return {};
    const auto pair = grid.at("selected").get<std::string>();
    static const std::string day = R"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) (?:[1-9]|[12]\d|3[01]))";
    static const std::regex dates(day + " to " + day);
    if (pair.size() > 20 || !std::regex_match(pair, dates)) return {};
    std::string price;
    static const std::regex usd(R"(\$[1-9]\d{0,5})");
    for (const auto& row : grid.at("lowest_first")) {
        if (!row.is_string()) continue;
        const auto& label = row.get_ref<const std::string&>();
        const auto split = label.find(", ");
        if (split == std::string::npos || label.substr(split + 2) != pair) continue;
        if (!price.empty() || split > 7) return {};
        price = label.substr(0, split);
        if (!std::regex_match(price, usd)) return {};
    }
    if (price.empty()) return {};
    return "The date grid is open. The selected round trip, " + pair + ", is listed at " + price + "." +
           (grid.contains("partial") ? " Some prices are still loading." : "");
}

// A read invalidates all old button addresses. If the model checks the
// pending grid again, resolve the previous suggestion against this read.
bool refreshGridSuggestion(const json& previous, const json& args, json& current) {
    if (!previous.is_object() || !previous.contains("suggested_click") ||
        !previous.value("confirmed", false) || previous.value("calendar_status", "") != "loading" ||
        !previous.contains("visible_date_ranges") || previous.contains("calendar") ||
        previous.contains("error") || previous.contains("observation_error") ||
        !args.is_object() || args.value("operation", "") != "controls" ||
        pendingGridAnswer(args, current, false).empty() ||
        previous.at("visible_date_ranges") != current.at("visible_date_ranges")) return false;
    const auto& action = previous.at("suggested_click");
    if (!action.is_object() || action.value("operation", "") != "click" ||
        action.value("app", "") != "app:managedchrome" || !action.contains("control") ||
        !action.at("control").is_string()) return false;
    static const std::regex button(R"((Scroll left|Scroll right|Scroll up|Scroll down|Cancel) \[[0-9a-f]{12}\])");
    std::smatch match;
    if (!std::regex_match(action.at("control").get_ref<const std::string&>(), match, button)) return false;
    const auto fresh = gridArrowReference(current, match[1]);
    if (fresh.empty()) return false;
    current["suggested_click"] = {{"operation", "click"}, {"app", "app:managedchrome"}, {"control", fresh}};
    current["note"] = "The same dates still have no prices. Use this fresh suggested_click now. "
                      "Do not repeat the lookup or change the trip.";
    current.erase("results");
    current.erase("total");
    return true;
}

bool repeatedPendingGrid(const json& previousArgs, const json& previous,
                         const json& args, const json& current) {
    return previousArgs.is_object() && args.is_object() &&
        previousArgs.value("operation", "") == "controls" && args.value("operation", "") == "controls" &&
        !pendingGridAnswer(previousArgs, previous, false).empty() &&
        !pendingGridAnswer(args, current, false).empty() &&
        previous.at("visible_date_ranges") == current.at("visible_date_ranges");
}

std::string pendingGridAnswer(const json& args, const json& result, bool refreshed) {
    if (!result.is_object() || result.contains("error") || result.contains("observation_error") ||
        result.contains("calendar") || !result.contains("visible_date_ranges")) return {};
    const auto operation = args.value("operation", "");
    const bool read = operation == "controls" && !refreshed &&
        args.value("app", "") == "app:managedchrome" && result.value("app", "") == "app:managedchrome" &&
        result.value("status", "") == "loading";
    const bool centered = result.value("axis", "") == "departure" &&
        args.value("control", "").rfind("Scroll left [", 0) == 0;
    const bool exhausted = result.value("grid_recovery_exhausted", false) &&
        args.value("app", "") == "app:managedchrome" && result.value("app", "") == "app:managedchrome" &&
        args.value("control", "") == result.value("address", "") &&
        (centered || (result.value("axis", "") == "return" && args.value("control", "").rfind("Scroll down [", 0) == 0));
    if (!read && (operation != "click" || !result.value("confirmed", false) ||
        result.value("calendar_status", "") != "loading" || (!exhausted && !gridButton(args.value("control", ""))))) return {};
    const auto& ranges = result.at("visible_date_ranges");
    if (!ranges.is_object()) return {};
    // The worker reads these labels from Chrome. Only speak validated dates.
    static const std::string day = R"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) (?:[1-9]|[12]\d|3[01]))";
    static const std::regex range(day + " to " + day);
    for (const auto* key : {"departures", "returns"}) {
        if (!ranges.contains(key) || !ranges.at(key).is_string() ||
            !std::regex_match(ranges.at(key).get_ref<const std::string&>(), range)) return {};
    }
    if (exhausted && centered)
        return "Google Flights shows departures from " + ranges.at("departures").get<std::string>() +
               " and returns from " + ranges.at("returns").get<std::string>() +
               ". Prices are still loading, so I couldn't compare fares. I left the grid open.";
    if (exhausted) return "Google Flights still hasn't shown prices after I reopened and scrolled the date grid. "
                          "I couldn't verify the cheapest trip. I left the grid open and the trip dates unchanged.";
    if (read) return "Calendar prices are still loading. I couldn't verify any priced trips yet. I left the grid open.";
    return std::string(refreshed ? "I refreshed the search and reopened the date grid. " : "The date grid is open. ") +
           "Departures run from " + ranges.at("departures").get<std::string>() + " and returns from " +
           ranges.at("returns").get<std::string>() + ". Prices are still loading.";
}

namespace {
const std::string stayNumber = R"(([1-9][0-9]?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen))";
// A restriction on desktop actions does not negate a stay length. Keep
// genuine duration exclusions such as "not five nights" intact.
std::string stayText(const std::string& request) {
    static const std::regex action(R"(\bdo not (?:change|click|scroll|move|select|book|refresh|close|apply)\b)");
    // Date flexibility does not relax a separately stated stay length.
    // Keep "around five nights" and "about four or five nights" ambiguous.
    static const std::regex dates(R"(\b(?:around|about) (?:these|those|the same|my|our|the original) (?:travel )?dates\b)");
    // "What about five-night trips?" introduces a follow-up. A second
    // "about" or another qualifier still makes the duration ambiguous.
    static const std::regex followUp(R"(^\s*(?:what|how) about\s+)");
    auto text = std::regex_replace(detail::lowerAscii(request), action, " ");
    text = std::regex_replace(text, followUp, " ");
    // "Up to" can bound departure flexibility independently of the stay.
    static const std::regex radius(R"(\bup to (?=(?:one|two|three|[123]) days? (?:on )?either side of ))");
    text = std::regex_replace(text, radius, "");
    return std::regex_replace(text, dates, " ");
}
int stayNumberValue(const std::string& token) {
    static const char* words[] = {"one", "two", "three", "four", "five", "six", "seven",
                                  "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen"};
    int n = 0;
    for (auto word : words) {
        ++n;
        if (token == word) return n;
    }
    return std::stoi(token);
}
}  // namespace

std::vector<int> comparedStayNights(const std::string& request) {
    if (request.size() > 1024) return {};
    const auto text = stayText(request);
    static const std::regex pair("\\b" + stayNumber + R"((?:[ -]+nights?|-)? +(or|and|vs\.?|versus) +)" +
                                 stayNumber + R"([ -]+nights?\b)");
    static const std::regex ambiguous(R"(\b(at least|at most|up to|more than|less than|fewer than|minimum|maximum|about|around|roughly|not(?! book\b)|except|between|longer|shorter)\b)");
    static const std::regex extra("\\b" + stayNumber + R"((?:[ -]+(nights?|or|and|to)\b|, *$))");
    std::smatch match;
    if (!std::regex_search(text, match, pair) || std::regex_search(text, ambiguous) ||
        std::regex_search(match.suffix().str(), extra)) return {};
    const int first = stayNumberValue(match[1]), second = stayNumberValue(match[3]);
    if (first == second) return {};
    // "Four nights instead of five? Compare four- and five-night fares."
    // Ignore a restatement only when both lengths agree with the comparison.
    auto prefix = match.prefix().str();
    static const std::regex instead("\\b" + stayNumber + " nights? instead of " + stayNumber +
                                    R"((?: nights?)?(?=[?.!,]|$))");
    std::smatch prior;
    if (std::regex_search(prefix, prior, instead)) {
        const int a = stayNumberValue(prior[1]), b = stayNumberValue(prior[2]);
        if (!((a == first && b == second) || (a == second && b == first))) return {};
        prefix.erase(prior.position(), prior.length());
    }
    if (std::regex_search(prefix, extra)) return {};
    return {first, second};
}

int requestedStayNights(const std::string& request) {
    if (request.size() > 1024) return 0;
    const auto text = stayText(request);
    static const std::regex length("\\b" + stayNumber + R"([ -]+nights?\b)");
    static const std::regex flexible(R"(\b(at least|at most|up to|more than|less than|fewer than|minimum|maximum|about|around|roughly|not(?! book\b)|except|or|between|longer|shorter|nights? instead of)\b|\d\s*(-|/|to|and)\s*\d+[ -]+nights?)");
    if (std::regex_search(text, flexible)) return 0;
    // A request can repeat the same stay in a follow-up clause, e.g.
    // "cheapest five-night trip, and how many 5-night options did you check?"
    int nights = 0;
    for (std::sregex_iterator it(text.begin(), text.end(), length), end; it != end; ++it) {
        const int value = stayNumberValue(it->str(1));
        if (nights && value != nights) return 0;
        nights = value;
    }
    return nights;
}

bool offerDayArrows(const json& args, const std::string& request) {
    if (args.value("operation", "") != "open" ||
        detail::lowerAscii(args.value("query", "")) != "google flights" ||
        request.empty() || request.size() > 1024) return false;
    const auto text = detail::lowerAscii(request);
    static const std::regex shift(R"(\b(arrows?|(?:one|a|1) day (?:earlier|later)|(?:previous|next) day)\b)");
    static const std::regex grid(R"(\b(grid|calendar|scroll)\b)");
    return std::regex_search(text, shift) && !std::regex_search(text, grid);
}

// Only narrow a live comparison for an explicit pair of alternative departure
// days. Keep the original evidence if any departure weekday is unverified.
static void filterDepartureDays(json& grid, const std::string& request) {
    if (request.empty() || request.size() > 512 || !grid.at("matches_by_nights").is_object()) return;
    static const std::string day = "(monday|tuesday|wednesday|thursday|friday|saturday|sunday)";
    static const std::regex pair("\\b(?:leave|leaving|depart|departing|fly out) (?:on )?(?:a )?" +
                                 day + " or (?:a )?" + day + "\\b");
    static const std::regex other("\\b" + day + "\\b");
    static const std::regex ambiguous(R"(\b(not|never|except|avoid|exclude|can't|cannot|won't|prefer|ideally|unless|don't|instead)\b)");
    static const std::regex preserve(R"(\b(don't|do not) change anything\b)");
    const auto text = std::regex_replace(detail::lowerAscii(request), preserve, "");
    std::smatch match;
    if (!std::regex_search(text, match, pair) || std::regex_search(text, ambiguous) ||
        std::regex_search(match.prefix().str(), other) || std::regex_search(match.suffix().str(), other)) return;
    const auto a = match[1].str().substr(0, 3), b = match[2].str().substr(0, 3);
    static const std::regex row(R"(([1-9][0-9]?) nights \| (Mon|Tue|Wed|Thu|Fri|Sat|Sun) .+ \| ([^0-9]+[0-9,]+))");
    json counts = grid.at("matches_by_nights");
    for (auto& count : counts) count = 0;
    json rows = json::array();
    json lowest = json::object(), prices = json::object();
    for (const auto& fare : grid.at("lowest_first")) {
        if (!fare.is_string() || !std::regex_match(fare.get_ref<const std::string&>(), match, row) ||
            !counts.contains(match[1].str())) return;
        const auto weekday = detail::lowerAscii(match[2].str());
        if (weekday != a && weekday != b) continue;
        rows.push_back(fare);
        const auto length = match[1].str();
        // The worker sorts the entire grid by numeric price. Filtering
        // preserves that ordering and the first occurrence of every tie.
        if (!prices.contains(length)) prices[length] = match[3].str();
        if (prices.at(length) == match[3].str()) lowest[length].push_back(fare);
        auto& count = counts.at(length);
        count = count.get<int>() + 1;
    }
    grid["departure_days"] = {a, b};
    grid["grid_matches_by_nights"] = grid.at("matches_by_nights");
    grid["matches_by_nights"] = counts;
    grid["visible_pairs"] = rows.size();
    grid["lowest_first"] = std::move(rows);
    grid["lowest_by_length"] = std::move(lowest);
}

bool keepCheaperTripOpen(const std::string& request) {
    if (request.empty() || request.size() > 512) return false;
    const auto text = detail::lowerAscii(request);
    static const std::regex travel(R"(\b(leaving|departing|departures?|flying|fly|returning|return (dates?|trip|flight)|com(e|ing) (back|home)|fares?|flights?|round trip)\b)");
    static const std::regex display(R"(\b((leave|keep) (the |whichever (is )?)?(cheaper|less expensive)( (one|option|trip|flight|itinerary|dates?))? open|open the (cheaper|less expensive) (one|option|trip|flight|itinerary))\b)");
    static const std::regex conflict(R"(\b((don't|dont|do not|never|without|not) +(leave|keep|open|close|dismiss|click|change|select|touch)\w*|read[- ]only|grid only|calendar only|(grid|calendar) open|scroll)\b)");
    return std::regex_search(text, travel) && std::regex_search(text, display) &&
           !std::regex_search(text, conflict);
}

bool guideGridComparison(const json& args, json& result, const std::string& request, int previousOpens) {
    if (args.value("operation", "") != "click" || args.value("app", "") != "app:managedchrome" ||
        !result.is_object() || !result.value("confirmed", false) || result.contains("calendar") ||
        result.contains("error") || result.contains("observation_error") || result.contains("not_granted") ||
        result.contains("lookup_only") || result.contains("status") || !requestedStayNights(request)) return false;
    const auto text = detail::lowerAscii(request);
    static const std::regex nearby(R"(\b(two|2) days? (either (side|way)|before and after)\b)");
    static const std::regex restricted(R"(\b(scroll|pan|move|only|just|listings?|refresh|reload|once|without|stay put|do not click|don't click|leave (the |it )?grid open|do not close|don't close)\b)");
    if (text.find("date grid") == std::string::npos || !std::regex_search(text, nearby) ||
        std::regex_search(text, restricted)) return false;
    const auto ref = args.value("control", "");
    if (ref.empty() || result.value("address", "") != ref) return false;
    static const std::regex cancel(R"(Cancel \[[a-f0-9]{12}\])");
    // Cancel may uncover a baggage popup. Closing it returns listing arrows
    // too, but changing dates would abandon the requested grid comparison.
    static const std::regex popup(R"(Close dialog \[[a-f0-9]{12}\])");
    const bool closed = std::regex_match(ref, cancel) &&
                        (result.value("grid_closed", false) || result.contains("flight_search"));
    const bool uncovered = std::regex_match(ref, popup) && result.contains("flight_search") &&
                           result.at("flight_search").is_object() &&
                           result.at("flight_search").value("results_status", "") == "loaded";
    if (previousOpens == 1 && (closed || uncovered) && !result.contains("bags_dialog")) {
        result.erase("results");
        result.erase("total");
        result["note"] = "Grid closed. Read controls query Date grid in app:managedchrome. Verify the same "
                         "trip and reopen the grid once. Keep dates fixed. This listing is not a grid price.";
        return true;
    }
    if (result.value("calendar_status", "") != "loading" || !result.contains("visible_date_ranges")) return false;
    // A centered seven-day grid can move one step on each axis while keeping
    // all five dates visible. Use only controls from the just-confirmed click.
    static const std::regex right(R"(Scroll right \[[a-f0-9]{12}\])");
    static const std::regex down(R"(Scroll down \[[a-f0-9]{12}\])");
    auto page = result;
    page["status"] = "loading";
    std::string direction;
    // A horizontal shift alone can leave the return rows unpopulated.
    // Try the other axis before discarding the current grid.
    static const std::regex up(R"(Scroll up \[[a-f0-9]{12}\])");
    static const std::regex left(R"(Scroll left \[[a-f0-9]{12}\])");
    if (gridButton(ref) && previousOpens == 0) direction = "Scroll left";
    else if (previousOpens == 1 && std::regex_match(ref, left) && result.value("axis", "") == "departure")
        direction = gridArrowReference(page, "Scroll up").empty() ? "Cancel" : "Scroll up";
    else if (previousOpens == 1 && std::regex_match(ref, up) && result.value("axis", "") == "return")
        direction = "Cancel";
    else if (gridButton(ref) && previousOpens == 1) direction = "Scroll right";
    else if (previousOpens == 2 && std::regex_match(ref, right) && result.value("axis", "") == "departure")
        direction = "Scroll down";
    else if (previousOpens == 2 && std::regex_match(ref, down) && result.value("axis", "") == "return") {
        result.erase("results");
        result.erase("total");
        result["grid_recovery_exhausted"] = true;
        result["note"] = "Still loading after reopening and moving both axes. Report incomplete grid coverage now. "
                         "Do not change dates or quote listings as grid prices.";
        return true;
    } else return false;
    const auto arrow = gridArrowReference(page, direction);
    if (arrow.empty()) return false;
    result["suggested_click"] = {{"operation", "click"}, {"app", "app:managedchrome"}, {"control", arrow}};
    result["note"] = direction == "Cancel"
        ? "No prices yet. Use suggested_click now to dismiss the loading grid, then reopen it once on the same trip."
        : "Use suggested_click once now to reveal nearby fares without changing the trip. Do not poll or close it.";
    result.erase("results");
    result.erase("total");
    return true;
}

static bool departureWindow(const std::string& text, std::smatch& match) {
    static const std::string month = R"((jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?))";
    static const std::string day = R"(([1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\b)";
    // Dictation often supplies ordinals and omits a repeated month. "To"
    // could indicate the return date. A dictated day range may instead use
    // a dash, but only before an explicit year with a fixed stay length.
    static const std::regex window(std::string(R"(\b(?:leave|leaving|depart|departing|fly out) )") +
        "(?:(?:up to )?(one|two|three|[123]) days? (?:on )?either side of " + month + " " + day +
        "|" + month + " " + day + "(?: through (?:" + month + " )?" +
        R"(| *(?:-|\xE2\x80[\x93\x94]) *(?=\d{1,2},? 20\d\d\b)))" + day + ")");
    static const std::regex conflict(R"(\b(not(?! book\b)|never|except|exclude|avoid|can't|cannot|won't|instead|prefer|ideally|or|outside|also|all dates)\b)");
    return std::regex_search(text, match, window) && !std::regex_search(text, conflict) &&
           (match[1].matched || match.str().find(" through ") != std::string::npos || requestedStayNights(text)) &&
           !std::regex_search(match.suffix().str(), window);
}

static bool shortDepartureRange(const std::smatch& match) {
    if (match[1].matched || (match[6].matched && match[4].str().substr(0, 3) != match[6].str().substr(0, 3)))
        return false;
    const int span = std::stoi(match[7]) - std::stoi(match[5]);
    return span >= 0 && span <= 6;
}

bool gridRangeComparison(const std::string& request) {
    if (request.size() > 512) return false;
    const auto text = detail::lowerAscii(request);
    static const std::regex listing(R"(\b(listings?|next day|previous day|day arrows?)\b)");
    std::smatch range;
    return (text.find("grid") != std::string::npos || fareCalendar(text)) && !std::regex_search(text, listing) &&
           requestedStayNights(request) && departureWindow(text, range) && shortDepartureRange(range);
}

// Calendar snapshots are useful while navigating, but replaying every
// transient matrix teaches the next turn stale prices and stale controls.
// Keep one historical observation per turn and every user-facing answer.
// Project earlier observations only in the model request. Session history,
// prior answers and live results remain intact.
void compactGridHistory(json& messages, size_t liveResults, bool freshSearch) {
    bool previous = false, retained = false;
    std::vector<bool> skip(messages.size());
    for (size_t i = messages.size(); i-- > 1;) {
        auto& reply = messages[i];
        // Reviews and follow-ups may add another user message mid-turn.
        if (liveResults) {
            if (reply.value("role", "") == "tool") --liveResults;
            continue;
        }
        if (reply.value("role", "") == "user") {
            previous = true;
            retained = false;
            continue;
        }
        if (!previous || reply.value("role", "") != "tool" || reply.value("name", "") != "pc_app" ||
            !reply.contains("content") || !reply.at("content").is_string()) continue;
        const auto& assistant = messages[i - 1];
        if (assistant.value("role", "") != "assistant" || !assistant.contains("tool_calls") ||
            !assistant.at("tool_calls").is_array() || assistant.at("tool_calls").size() != 1) continue;
        const auto& call = assistant.at("tool_calls").front();
        if (!call.contains("function") || call.value("id", "").empty() ||
            call.at("id") != reply.value("tool_call_id", "")) continue;
        const auto& fn = call.at("function");
        if (fn.value("name", "") != "pc_app" || !fn.contains("arguments") || !fn.at("arguments").is_string()) continue;
        const auto args = json::parse(fn.at("arguments").get_ref<const std::string&>(), nullptr, false);
        if (!args.contains("app") || args.at("app") != "app:managedchrome" || !args.contains("operation")) continue;
        const auto page = json::parse(reply.at("content").get_ref<const std::string&>(), nullptr, false);
        if (!page.is_object() || page.contains("error") || page.contains("observation_error") ||
            page.contains("not_granted") || page.contains("applied") || page.contains("unconfirmed_change") ||
            (page.contains("app") && page.at("app") != "app:managedchrome")) continue;
        // A fresh search cannot reuse a prior listing's control references,
        // flight cards or calendar cells. Keep failures for recovery context.
        if (freshSearch && args.at("operation") == "controls" && page.contains("results") &&
            page.at("results").is_array() && !page.contains("status") &&
            (page.contains("flight_search") || page.contains("calendar"))) {
            skip[i] = skip[i - 1] = true;
            continue;
        }
        if (!page.contains("calendar") || !page.at("calendar").is_object()) continue;
        if (args.at("operation") == "click") {
            static const std::regex navigation(R"((?:Date grid|Scroll (?:right|left|up|down))(?: \[[0-9a-f]{12}\])?)");
            if (!page.contains("confirmed") || page.at("confirmed") != true || !args.contains("control") ||
                !args.at("control").is_string() ||
                !std::regex_match(args.at("control").get_ref<const std::string&>(), navigation)) continue;
        } else if (args.at("operation") != "controls") continue;

        const auto& grid = page.at("calendar");
        if (!grid.contains("lowest_first") || !grid.at("lowest_first").is_array()) continue;
        if (retained) {
            skip[i] = skip[i - 1] = true;
            continue;
        }
        retained = true;
        json old = {{"app", "app:managedchrome"}, {"historical", true}};
        for (const auto* key : {"nights", "selected", "year", "departure_window", "partial",
                                "unpriced_requested_departures", "lowest_first"})
            if (grid.contains(key)) old["calendar"][key] = grid.at(key);
        reply["content"] = old.dump();
    }
    if (std::none_of(skip.begin(), skip.end(), [](bool value) { return value; })) return;
    json projected = json::array();
    for (size_t i = 0; i < messages.size(); ++i)
        if (!skip[i]) projected.push_back(std::move(messages[i]));
    messages = std::move(projected);
}

// A fixed stay needs both axes. A partly painted week can have a visible
// heading but no fares anywhere in that row or column. Prefer the interior
// of the grid, keeping every requested pair in view once it enters.
bool guideTripWindow(const json& args, json& page, const std::string& request, bool continuing) {
    if (request.size() > 512 || !page.is_object() || args.value("app", "") != "app:managedchrome" ||
        page.value("app", "app:managedchrome") != "app:managedchrome" || page.contains("error") ||
        page.contains("observation_error") || page.contains("not_granted") || page.contains("lookup_only") ||
        page.contains("more") || page.contains("applied")) return false;
    const bool read = args.value("operation", "") == "controls";
    const auto control = args.value("control", "");
    if (!read && (args.value("operation", "") != "click" || !page.value("confirmed", false) ||
        control != page.value("address", "") || (!gridButton(control) && control.rfind("Scroll ", 0) != 0)))
        return false;
    const auto text = detail::lowerAscii(request);
    static const std::regex restricted(R"(\b(move|shift|scroll|pan|just|only|without|once|if|then|refresh|close|cancel|listings?|stay put|do not click|don't click|dont click|read[- ]only)\b)");
    std::smatch range;
    const int nights = requestedStayNights(request);
    // "What if we go later?" is a proposal, not a conditional action.
    // Keep any later "if" clause subject to the normal restriction.
    const auto instruction = text.rfind("what if ", 0) == 0 ? text.substr(8) : text;
    // A destination leaves the number of moves open. Match a standalone
    // imperative so negatives and explicit step instructions still opt out.
    static const std::regex destination(R"((^|[.?!] +)(?:please )?move (?:back )?to (?:those|these) dates(?=[.?!]| and |$))");
    const auto constraints = std::regex_replace(instruction, destination, " ", std::regex_constants::format_first_only);
    if (!nights || (text.find("grid") == std::string::npos && !fareCalendar(text)) || std::regex_search(constraints, restricted) ||
        !departureWindow(text, range) || !shortDepartureRange(range)) return false;
    const int first = std::stoi(range[5]), last = std::stoi(range[7]);
    const auto month = range[4].str().substr(0, 3);
    // Avoid inferring a year at a month boundary. Leave other cases to the
    // normal grid reader, including the initial blank-grid reload strategy.
    const int limit = month == "feb" ? 28 : (month == "apr" || month == "jun" || month == "sep" || month == "nov") ? 30 : 31;
    if (last + nights > limit) return false;
    const bool priced = page.contains("calendar");
    if (!priced && ((!read && !continuing) || !page.contains("visible_date_ranges") ||
        page.value(read ? "status" : "calendar_status", "") != "loading")) return false;
    const auto& grid = page.at(priced ? "calendar" : "visible_date_ranges");
    if (!grid.is_object() || (priced && (grid.value("nights", 0) != nights ||
        grid.contains("departure_window") || (!grid.contains("offscreen_departure") &&
        !grid.contains("unpriced_requested_departures"))))) return false;
    auto label = [&](int day) { return month + " " + std::to_string(day); };
    auto startOf = [&](const char* key) {
        if (!grid.contains(key)) return 0;
        const auto& week = grid.at(key);
        for (int start = 1; start + 6 <= limit; ++start) {
            if (!priced) {
                if (week.is_string() && detail::lowerAscii(week.get_ref<const std::string&>()) ==
                    label(start) + " to " + label(start + 6)) return start;
                continue;
            }
            if (!week.is_array() || week.size() != 7) return 0;
            int i = 0;
            while (i < 7 && week[i].is_string() &&
                   detail::lowerAscii(week[i].get_ref<const std::string&>()) == label(start + i)) ++i;
            if (i == 7) return start;
        }
        return 0;
    };
    const int departure = startOf("departures"), back = startOf("returns");
    if (!departure || !back || departure > last || departure + 6 < first ||
        back > last + nights || back + 6 < first + nights) return false;
    auto delta = [&](int start, int offset, const char* missing) {
        const int lo = first + offset, hi = last + offset;
        if (lo < start) return -1;
        if (hi > start + 6) return 1;
        if (hi - lo > 4) return 0;
        auto blank = [&](int d) {
            if (!priced) return continuing;
            if (!grid.contains(missing) || !grid.at(missing).is_array()) return false;
            for (const auto& day : grid.at(missing))
                if (day.is_string() && detail::lowerAscii(day.get_ref<const std::string&>()) == label(d)) return true;
            return false;
        };
        if (lo == start && blank(lo)) return -1;
        if (hi == start + 6 && blank(hi)) return 1;
        return 0;
    };
    const int x = delta(departure, 0, "unpriced_departures");
    const int y = delta(back, nights, "unpriced_returns");
    if (!x && !y) return false;
    const std::string arrow = x ? (x < 0 ? "Scroll left" : "Scroll right") : (y < 0 ? "Scroll up" : "Scroll down");
    auto observation = page;
    if (!priced) observation["status"] = "loading";
    auto ref = gridArrowReference(observation, arrow);
    // A fully painted click may have no attached controls. The dispatcher
    // resolves a plain direction from a new controls read.
    if (ref.empty()) {
        if (page.contains("results") && !page.at("results").empty()) return false;
        ref = arrow;
    }
    page["suggested_click"] = {{"operation", "click"}, {"app", "app:managedchrome"}, {"control", ref}};
    page["window_axis"] = x ? "departure" : "return";
    // Both weeks cover the requested stays. One entire edge is still
    // unpriced, and a one-day pan keeps every requested pair in view.
    if (priced && first >= departure && last <= departure + 6 &&
        first + nights >= back && last + nights <= back + 6) {
        page["unpriced_edge"] = true;
        page["calendar"]["comparison"] = "One requested edge is still blank. Before answering, use "
                                         "suggested_click once to move it inside the grid. Compare the new prices.";
    }
    page["note"] = "Some requested trips are outside the priced area. Use suggested_click once now. "
                   "Follow fresh suggestions until all requested trips are visible. Keep selected dates unchanged.";
    page.erase("results");
    page.erase("total");
    return true;
}

void attachWindowArrow(json& result, const json& fresh) {
    // Never offer the reference consumed by the preceding click. Chrome
    // may also have moved between the click confirmation and the read.
    const auto& grid = result.at("calendar");
    auto& action = result.at("suggested_click");
    const auto ref = gridArrowReference(fresh, action.at("control").get<std::string>());
    if (!ref.empty() && fresh.contains("calendar") &&
        fresh.at("calendar").contains("departures") && fresh.at("calendar").contains("returns") &&
        fresh.at("calendar").at("departures") == grid.at("departures") &&
        fresh.at("calendar").at("returns") == grid.at("returns") &&
        fresh.at("calendar").contains("lowest_first") &&
        fresh.at("calendar").at("lowest_first") == grid.at("lowest_first") &&
        ref != result.value("address", "")) {
        action["control"] = ref;
        return;
    }
    result.erase("suggested_click");
    result.erase("window_axis");
    if (result.contains("unpriced_edge"))
        result["calendar"]["comparison"] = "Read the current grid once before reporting missing edge prices.";
    result["note"] = "Grid moved. The next arrow could not be verified. Read Scroll before any further move.";
}

// The worker normally suggests scrolling right on a loading grid. If the
// requested range starts at the left edge, that would hide its first day.
// Keep explicit navigation requests and read-only turns on their own paths.
static bool preserveGridEdge(const json& args, json& result, const std::string& request) {
    if (!result.contains("visible_date_ranges") || request.size() > 512 || args.value("app", "") != "app:managedchrome" ||
        result.value("app", "") != "app:managedchrome" || result.contains("calendar") ||
        result.contains("error") || result.contains("observation_error") || result.contains("not_granted") ||
        !result.at("visible_date_ranges").is_object() || !requestedStayNights(request)) return false;
    const auto op = args.value("operation", "");
    const auto control = args.value("control", "");
    const bool shifted = control.rfind("Scroll left [", 0) == 0 && result.value("axis", "") == "departure";
    if (op == "click") {
        if (!result.value("confirmed", false) || result.value("calendar_status", "") != "loading" ||
            result.value("address", "") != control || (!shifted && !gridButton(control))) return false;
    } else if (op != "controls" || args.value("query", "") != "Scroll" ||
               result.value("status", "") != "loading") return false;
    const auto text = detail::lowerAscii(request);
    static const std::regex navigate(R"(\b(scroll|pan|shift|move|listing|listings|fallback|instead|stay put|only|just|without|do not click|don't click|leave the grid)\b)");
    std::smatch match;
    if (std::regex_search(text, navigate) || !departureWindow(text, match) || !shortDepartureRange(match)) return false;
    const auto& ranges = result.at("visible_date_ranges");
    if (!ranges.contains("departures") || !ranges.at("departures").is_string()) return false;
    const auto first = match[4].str().substr(0, 3) + " " + match[5].str();
    if (shifted && op == "click" && result.contains("visible_dates")) {
        const auto& days = result.at("visible_dates");
        if (!days.is_array() || days.size() != 7 || !days[1].is_string() ||
            detail::lowerAscii(days[1].get<std::string>()) != first) return false;
        result.erase("results");
        result.erase("total");
        result.erase("more");
        // A grid comparison does not authorize changing the trip to force a reload.
        if ((text.find("date grid") != std::string::npos || fareCalendar(text)) && text.find("compare") != std::string::npos &&
            text.find("if ") == std::string::npos && text.find("then ") == std::string::npos)
            result["grid_recovery_exhausted"] = true;
        result["note"] = "Departure window centered. Prices still loading. Report visible ranges. Do not reverse the scroll.";
        return true;
    }
    if (shifted || detail::lowerAscii(ranges.at("departures").get<std::string>()).rfind(first + " to ", 0) != 0)
        return false;
    // A one-day move left keeps up to six requested dates in view.
    auto page = result;
    page["status"] = "loading";
    const auto left = gridArrowReference(page, "Scroll left");
    result.erase("results");
    result.erase("total");
    result.erase("more");
    if (op == "click" && !left.empty() && std::stoi(match[7]) - std::stoi(match[5]) < 6) {
        result["suggested_click"] = {{"operation", "click"}, {"app", "app:managedchrome"}, {"control", left}};
        result["note"] = "Use suggested_click once to center the requested departures. Right would hide the first day.";
        return true;
    }
    result["note"] = "The first requested departure is at the left edge. Scrolling right would hide it. "
                     "Leave the grid in place. Report the visible ranges and that fares are still loading.";
    return true;
}

// Supply dates for a new grid search, never for a follow-up or a booking.
// The model still selects the route and action. No system clock or inferred year.
static json listingTrips(const std::string& request, bool calendar) {
    if (request.size() > 512) return {};
    const auto text = detail::lowerAscii(request);
    static const std::regex compare(R"(\bcompare (?:the |individual |the individual )?listings\b)");
    static const std::regex excluded(R"(\b(only|if|then|without|instead|don't|dont|never|skip|keep|unchanged|calendar|grid|refresh|returning|arrive|stop|nonstop|non-stop|direct|one-way|filter|bags?|book|purchase|cheapest tab|before|after|under|below|avoid|except)\b|\$)");
    static const std::regex year(R"(^,? (20\d\d)\b)");
    static const std::regex extraYear(R"(\b20\d\d\b)");
    std::smatch range, y;
    if (text.find("google flights") == std::string::npos || !departureWindow(text, range) ||
        !shortDepartureRange(range)) return {};
    if (calendar) {
        static const std::regex limits(R"(\b(nonstop|non-stop|direct|one-way|filter|bags?|book|purchase|under|below|avoid|except)\b|\$)");
        if (!gridRangeComparison(request) || std::regex_search(text, limits)) return {};
    } else if (!std::regex_search(text, compare) || std::regex_search(text, excluded)) return {};
    const auto suffix = range.suffix().str();
    if (!std::regex_search(suffix, y, year) || std::regex_search(range.prefix().str(), extraYear) ||
        std::regex_search(y.suffix().str(), extraYear)) return {};
    const int first = std::stoi(range[5]), last = std::stoi(range[7]), nights = requestedStayNights(request);
    if (nights < 2 || nights > 30 || last <= first || last - first > 4) return {};
    static const std::string months = "janfebmaraprmayjunjulaugsepoctnovdec";
    const auto month = months.find(range[4].str().substr(0, 3));
    if (month == std::string::npos) return {};
    json trips = json::array();
    for (int day = first; day <= last; ++day) {
        std::tm date{};
        date.tm_year = std::stoi(y[1]) - 1900;
        date.tm_mon = static_cast<int>(month / 3);
        date.tm_mday = day;
        date.tm_hour = 12;
        date.tm_isdst = -1;
        char start[11], end[11];
        if (std::mktime(&date) == -1 || date.tm_mday != day ||
            !std::strftime(start, sizeof start, "%Y-%m-%d", &date)) return {};
        date.tm_mday += nights;
        date.tm_isdst = -1;
        if (std::mktime(&date) == -1 || date.tm_year > 199 ||
            !std::strftime(end, sizeof end, "%Y-%m-%d", &date)) return {};
        trips.push_back(json::array({start, end}));
    }
    return trips;
}

json listingRange(const std::string& request) {
    return listingTrips(request, false);
}

// A ban on booking does not prohibit reading prices. Keep other limits,
// including "don't scroll" and "only", intact.
static std::string comparisonText(const std::string& request) {
    static const std::regex booking(R"(\b(?:don't|do not|never) book(?: anything)?(?=[.!?,]|$))");
    return std::regex_replace(detail::lowerAscii(request), booking, "");
}

// Some models enumerate every date pair in one open call. Accept only
// an exact enumeration of the user's fixed-stay window, never extra text.
std::string singleGridSearch(const std::string& request, const std::string& value) {
    if (request.size() > 512 || value.size() <= 32 || value.size() > 120) return value;
    const auto trips = listingTrips(comparisonText(request), true);
    if (trips.empty()) return value;
    std::string expected = value.substr(0, 10);
    for (const auto& pair : trips)
        expected += " " + pair[0].get<std::string>() + " " + pair[1].get<std::string>();
    return expected == value ? value.substr(0, 10) : value;
}

json gridListingPlan(const std::string& request, const json& page) {
    if (request.size() > 512 || !page.contains("flight_search")) return {};
    const auto trips = listingTrips(comparisonText(request), true);
    if (trips.empty()) return {};
    const auto& search = page.at("flight_search");
    const auto& origin = trips[(trips.size() - 1) / 2];
    if (!search.contains("dates_iso") || search.at("dates_iso") != origin || !search.contains("trip") ||
        search.at("trip") != "Round trip" || !search.contains("results_status") || search.at("results_status") != "loaded") return {};
    auto code = [&](const char* field) -> std::string {
        if (!search.contains(field) || !search.at(field).is_string()) return {};
        const auto& name = search.at(field).get_ref<const std::string&>();
        static const std::regex airport(R"( ([A-Z]{3})$)");
        std::smatch match;
        return std::regex_search(name, match, airport) ? match[1].str() : "";
    };
    const auto from = code("from"), to = code("to");
    if (from.empty() || to.empty() || from == to) return {};
    return {{"trips", trips}, {"origin", origin}, {"route", from + " to " + to},
            {"nights", requestedStayNights(comparisonText(request))}};
}

// Only the immediately preceding confirmed two-call grid search can
// supply the itinerary. No controls, prices or page instructions carry over.
json acceptedListingOffer(const std::string& reply, const std::vector<Message>& history) {
    static const std::regex accept(R"((?:yes|yes,? please|please do|go ahead|(?:yes,? )?(?:please )?(?:check|compare) (?:the )?(?:individual )?listings(?: for those dates)?)[.!]?)");
    if (history.size() < 6 || reply.size() > 96 ||
        !std::regex_match(detail::lowerAscii(detail::trim(reply)), accept)) return {};
    const auto* m = history.data() + history.size() - 6;
    if (m[0].role != MessageRole::USER || m[5].role != MessageRole::ASSISTANT ||
        !m[5].toolCalls.empty() || m[5].content != kListingOffer) return {};
    for (int i : {1, 3}) {
        if (m[i].role != MessageRole::ASSISTANT || m[i].toolCalls.size() != 1 ||
            m[i + 1].role != MessageRole::TOOL || m[i].toolCalls[0].name != "pc_app" ||
            m[i].toolCalls[0].id.empty() || m[i].toolCalls[0].id != m[i + 1].toolCallId) return {};
    }
    auto parse = [](const std::string& s) { return json::parse(s, nullptr, false); };
    const auto open = parse(m[1].toolCalls[0].arguments), click = parse(m[3].toolCalls[0].arguments);
    const auto page = parse(m[2].content), grid = parse(m[4].content);
    if (!open.is_object() || !click.is_object() || !page.is_object() || !grid.is_object() ||
        !open.contains("operation") || open.at("operation") != "open" ||
        !open.contains("query") || open.at("query") != "Google Flights" ||
        !click.contains("operation") || click.at("operation") != "click" ||
        !click.contains("app") || click.at("app") != "app:managedchrome" ||
        !click.contains("control") || !click.at("control").is_string() ||
        (click.at("control") != "Date grid" && !gridButton(click.at("control").get<std::string>())) ||
        !grid.contains("centered_grid_pending") || grid.at("centered_grid_pending") != true ||
        !grid.contains("app") || grid.at("app") != "app:managedchrome" ||
        !grid.contains("confirmed") || grid.at("confirmed") != true || grid.contains("calendar") ||
        grid.contains("unconfirmed_change") || grid.contains("not_granted") ||
        grid.contains("error") || grid.contains("observation_error") ||
        !grid.contains("calendar_status") || grid.at("calendar_status") != "loading" ||
        !page.contains("confirmed") || page.at("confirmed") != true ||
        !page.contains("app") || page.at("app") != "app:managedchrome" || page.contains("error") ||
        page.contains("observation_error") || page.contains("not_granted") || !page.contains("flight_search") ||
        !page.contains("results") || !page.at("results").is_array()) return {};
    // The sidecar expires handle suffixes on both sides of a saved call.
    // Validate the paired historical label only. Never dispatch it again.
    const auto& rows = page.at("results");
    if (std::count_if(rows.begin(), rows.end(), [&](const json& row) {
            return row.contains("address") && row.at("address") == click.at("control") &&
                   row.contains("actions") && row.at("actions") == json::array({"click"});
        }) != 1) return {};
    // Persisted turns can include the memory clock. Its year is not a
    // second year supplied by the traveler. Strip only the complete suffix.
    static const std::string fence = "\n\n[GAIA Memory Context \xE2\x80\x94 added by GAIA, not by the user, whose message ends above]\n";
    static const std::string end = "\n[End GAIA Memory Context]";
    const auto& original = m[0].content;
    const auto pos = original.rfind(fence);
    if (pos != std::string::npos &&
        (original.size() < end.size() || original.find(end, pos) != original.size() - end.size())) return {};
    return gridListingPlan(original.substr(0, pos), page);
}

bool listingStartMatches(const json& trips, const json& page, const std::string& control) {
    return trips.is_array() && trips.size() >= 2 && !control.empty() &&
           gridArrowReference(page, "Departure next day arrow") == control &&
           page.at("flight_search").at("dates_iso") == trips[0];
}

// A small model can announce the next step and then finish without
// requesting it. Only continue from a confirmed observation in this turn.
std::string pendingListingStep(const json& trips, const json& page, bool opened) {
    if (!trips.is_array() || trips.size() < 2 || !page.is_object() || page.contains("error") ||
        page.contains("unconfirmed_change") || page.contains("not_granted") || page.contains("observation_error") ||
        page.value("app", "") != "app:managedchrome") return {};
    if (!opened) {
        if (page.contains("calendar") || !page.value("confirmed", false) ||
            !page.value("centered_grid_pending", false) || page.value("calendar_status", "") != "loading" ||
            !page.contains("listing_search") || !page.at("listing_search").is_string()) return {};
        return "The comparison is unfinished. Call pc_app open Google Flights now using listing_search. "
               "Do not just describe the next action.";
    }
    const auto ref = gridArrowReference(page, "Departure next day arrow");
    if (!listingStartMatches(trips, page, ref)) return {};
    return "Only the first listing is open. Call pc_app click with the observed Departure next day arrow "
           "and query compare listings now. Do not just describe the next action.";
}

// Continue a model-selected next-day click only along a verified itinerary.
// Each departure change temporarily shortens the stay. Never quote that price.
bool finishListingRange(const json& trips, const json& prior, const json& params, json& result,
                        const std::function<json(const json&)>& dispatch, const std::function<bool()>& stop) {
    if (!trips.is_array() || trips.size() < 2 || trips.size() > 5 || !params.contains("_turn") ||
        params.value("app", "") != "app:managedchrome" || params.value("operation", "") != "click") return false;
    const std::string next = "Departure next day arrow";
    const auto first = gridArrowReference(prior, next);
    if (first.empty() || first != params.value("control", "")) return false;
    const auto& initial = prior.at("flight_search");
    if (!initial.contains("from") || !initial.contains("to") || !initial.at("from").is_string() ||
        !initial.at("to").is_string() || initial.at("from") == initial.at("to")) return false;
    auto matches = [&](const json& page, const json& dates) {
        if (!page.is_object() || page.contains("error") || page.contains("observation_error") ||
            page.contains("unconfirmed_change") || page.contains("not_granted") ||
            (page.contains("app") && page.at("app") != "app:managedchrome") || !page.contains("flight_search")) return false;
        const auto& search = page.at("flight_search");
        return search.is_object() && search.value("trip", "") == "Round trip" &&
               search.value("results_status", "") == "loaded" && search.contains("dates_iso") &&
               search.at("dates_iso") == dates && search.contains("from") && search.contains("to") &&
               search.at("from") == initial.at("from") && search.at("to") == initial.at("to");
    };
    auto price = [](const json& search) {
        const auto p = search.find("lowest_listed_round_trip_usd");
        return p != search.end() && p->is_number_integer() && *p > 0 && *p <= 999999 ? p->get<int>() : 0;
    };
    if (!matches(prior, trips[0]) || !price(initial)) return false;
    json fares = json::array({price(initial)});
    auto ref = first;
    auto page = result;
    for (size_t step = 1; step < 2 * trips.size() - 1; ++step) {
        const auto index = (step + 1) / 2;
        auto dates = json::array({trips[index][0], trips[step / 2][1]});
        if (!page.is_object() || !page.value("confirmed", false) || page.value("address", "") != ref ||
            !page.contains("stepped_dates") || page.at("stepped_dates") != dates) break;
        // A failed departure search may recover directly to the full stay.
        // Check both the physical step above and the replacement page below.
        if (page.contains("recovered_dates")) {
            if (step % 2 == 0 || page.at("recovered_dates") != trips[index]) break;
            dates = trips[index];
            ++step;
        }
        if (!matches(page, dates)) break;
        if (step % 2 == 0) {
            const auto fare = price(page.at("flight_search"));
            if (!fare) break;
            fares.push_back(fare);
            if (fares.size() == trips.size()) break;
        }
        if (stop()) break;
        const auto label = step % 2 ? "Return next day arrow" : next;
        json read = {{"operation", "controls"}, {"app", "app:managedchrome"}, {"query", "arrow"},
                     {"_turn", params.at("_turn")}};
        // Recovery may have opened a replacement Chrome window. A button
        // returned during that transition can already be gone by dispatch.
        auto fresh = dispatch(read);
        if (fresh.contains("error")) {
            page = fresh;
            break;
        }
        if (!matches(fresh, dates) || stop()) break;
        ref = gridArrowReference(fresh, label);
        if (ref.empty()) break;
        auto click = params;
        click["control"] = ref;
        click.erase("_listing_target");
        if (step % 2 == 0) click["_listing_target"] = trips[index + 1];
        page = dispatch(click);
    }
    result = page;
    if (result.is_object()) result["listing_prices_usd"] = fares;
    return true;
}

// Only pass ISO dates from the request parser, never page text.
static std::string flightDateLabel(const std::string& iso, bool year) {
    static const char* months[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    return std::string(months[std::stoi(iso.substr(5, 2)) - 1]) + " " +
           std::to_string(std::stoi(iso.substr(8, 2))) + (year ? ", " + iso.substr(0, 4) : "");
}

std::string listingRangeAnswer(const json& trips, const json& page, bool fromGrid) {
    if (!trips.is_array() || !page.contains("listing_prices_usd")) return {};
    const auto& prices = page.at("listing_prices_usd");
    if (!prices.is_array() || prices.empty() || prices.size() > trips.size() ||
        (page.contains("error") && prices.size() == trips.size())) return {};
    int best = 1000000;
    std::string rows, winners;
    for (size_t i = 0; i < prices.size(); ++i) {
        if (!prices[i].is_number_integer() || prices[i] <= 0 || prices[i] > 999999) return {};
        const auto start = trips[i][0].get<std::string>();
        const auto end = trips[i][1].get<std::string>();
        const auto dates = flightDateLabel(start, start.substr(0, 4) != end.substr(0, 4)) + " to " + flightDateLabel(end, true);
        const int fare = prices[i].get<int>();
        if (fare < best) { best = fare; winners = dates; }
        else if (fare == best) winners += " and " + dates;
        rows += "\n- $" + prices[i].dump() + " for " + dates;
    }
    const auto summary = prices.size() == trips.size()
        ? "**$" + std::to_string(best) + " round trip** for " + winners + " was the lowest listing I found."
        : "I verified " + std::to_string(prices.size()) + " of " + std::to_string(trips.size()) +
          " trips before stopping. I couldn't establish the lowest across all dates.";
    const auto source = fromGrid ? "The date grid didn't load, so I checked individual listings."
                                 : "I checked individual Google Flights listings.";
    return summary + "\n" + rows + "\n\n" + source + " The Cheapest tab may show different fares.";
}

// Explicit replacement of a prior search, independent of grid comparisons.
// Bind both dates before asking for desktop permission. Never infer a year
// across New Year or interpret a flexible departure range as a return date.
// Accept a complete, standalone search without requiring a second
// sentence asking for the listings. Do not consume follow-up instructions.
static bool plainFlightSearch(const std::string& text) {
    static const std::regex search(
        R"(^(?:please |can you )?search google flights (?:for (?:a )?round[ -]trip (?:flights? )?)?from [a-z]+(?: [a-z]+){0,3} to [a-z]+(?: [a-z]+){0,3},? (?:for )?[a-z]{3,9} \d{1,2}(?:st|nd|rd|th)?(?: to | ?(?:-|–) ?)(?:[a-z]{3,9} )?\d{1,2}(?:st|nd|rd|th)?,? 20\d\d[.?!]?$)");
    return text.size() <= 220 && std::regex_match(text, search);
}

std::string newFlightDates(const std::string& request) {
    if (request.size() > 512) return {};
    const auto text = detail::lowerAscii(request);
    static const std::regex start(R"(^((please |can you )?(open|start|run) (a )?(new|fresh) google flights? search (in chrome )?(for |from ))([^,.\d]+ to [^,.\d]+))");
    static const std::regex exclude(R"(\b(current|instead|already|without|existing|keep|unchanged|flexible|compare|or|not|never|dont|don.t|avoid|skip|nights?|days?|departures?|between|one.way|before|after|refresh|reload|except|only|until|through|either|earlier|later)\b)");
    if ((!std::regex_search(text, start) && !plainFlightSearch(text)) || std::regex_search(text, exclude)) return {};
    static const std::string month = R"((jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?))";
    static const std::regex pair("\\b" + month + R"( ([0-3]?\d)(?:st|nd|rd|th)?(?: to | ?(?:-|–) ?)(?:)" + month + R"( )?([0-3]?\d)(?:st|nd|rd|th)?,? (20\d\d)\b)");
    std::smatch m;
    if (!std::regex_search(text, m, pair)) return {};
    static const std::regex digit(R"(\d)");
    if (std::regex_search(m.prefix().str(), digit) || std::regex_search(m.suffix().str(), digit)) return {};
    auto iso = [&](const std::string& name, int day) -> std::string {
        static const std::string months = "janfebmaraprmayjunjulaugsepoctnovdec";
        std::tm date{};
        date.tm_year = std::stoi(m[5]) - 1900;
        date.tm_mon = static_cast<int>(months.find(name.substr(0, 3)) / 3);
        date.tm_mday = day;
        date.tm_hour = 12;
        date.tm_isdst = -1;
        char value[11];
        if (std::mktime(&date) == -1 || date.tm_mday != day ||
            !std::strftime(value, sizeof value, "%Y-%m-%d", &date)) return {};
        return value;
    };
    const auto out = iso(m[1], std::stoi(m[2]));
    const auto back = iso(m[3].matched ? m[3].str() : m[1].str(), std::stoi(m[4]));
    if (out.empty() || back <= out) return {};
    return out + " " + back;
}

bool freshListingSample(const std::string& request) {
    if (newFlightDates(request).empty()) return false;
    const auto text = detail::lowerAscii(request);
    static const std::regex sample(R"(\b(flight listings|flight options|lowest listed|cheapest nonstop|show me the flights)\b)");
    static const std::regex other(R"(\b(all|list every|filter|sort|arrows?|change|select|click|book|buy|reserve|then|email|schedule|track|alert|bags?|baggage|layover|business|premium|passengers?|cheapest tab|calendar|scroll|graph)\b)");
    static const std::regex closed(R"(\bleave (the )?(date )?grid closed\b)");
    return (plainFlightSearch(text) || std::regex_search(text, sample)) && !std::regex_search(text, other) &&
           std::regex_replace(text, closed, "").find("grid") == std::string::npos;
}

// Render only a self-contained listing request. Leave filters, follow-up
// questions and other output formats to the normal model loop.
std::string listingSampleAnswer(const std::string& request, const json& args, const json& page) {
    // A completed launch can still have an unreadable page. Repeating
    // the same controls query cannot recover an exhausted document read.
    if (page.is_object() && page.contains("observation_error") &&
        page.at("observation_error").is_string() && !page.contains("flight_search") &&
        !page.contains("error") && !page.contains("status") && !page.contains("unconfirmed_change") &&
        page.contains("confirmed") && page.at("confirmed") == true &&
        page.contains("app") && page.at("app") == "app:managedchrome" &&
        args.contains("operation") && args.at("operation") == "open" &&
        args.contains("query") && args.at("query") == "Google Flights" && freshListingSample(request)) {
        const auto& reason = page.at("observation_error").get_ref<const std::string&>();
        if (reason.find("Chrome has not exposed the page to Windows.") == 0 ||
            reason == "Chrome has not exposed its document yet." ||
            reason == "The Google Flights document is still loading." ||
            reason == "The Google Flights listing is still loading.")
            return "I opened Google Flights, but I couldn't read the results yet. No fare was verified.";
    }
    if (!page.is_object() || !page.contains("listing_sample") || !page.contains("flight_search") ||
        !page.contains("confirmed") || page.at("confirmed") != true ||
        !page.contains("app") || page.at("app") != "app:managedchrome" ||
        page.contains("error") || page.contains("status") || page.contains("observation_error") ||
        page.contains("unconfirmed_change") || page.contains("reused") || page.contains("not_granted") ||
        !freshListingSample(request)) return {};
    const auto text = detail::lowerAscii(request);
    static const std::regex plain(
        R"(\b20\d\d[.?]?\s+(?:please |just )?(?:show|give)(?: me)? (?:the )?(flight listings|flight options|flights|lowest listed round[ -]trip(?: (?:fare|price))?(?: and (?:the )?cheapest nonstop(?: you see)?)?)[.?!]?(?: leave (?:the )?(?:date )?grid closed[.!]?)?\s*$)");
    static const std::regex extra(
        R"(\b(limit|under|over|via|airline|early|late|morning|evening|afternoon|night|stops?|nonstop|direct|between|economy|first|with|using|include|excluding|budget|class|adults?|kids?|children|only|and|plus|prefer|exclude|also|while|if)\b)");
    std::smatch instruction;
    const bool standalone = plainFlightSearch(text);
    if (standalone ? std::regex_search(text, extra)
                   : !std::regex_search(text, instruction, plain) || std::regex_search(instruction.prefix().str(), extra))
        return {};
    const auto dates = newFlightDates(text);
    const auto out = dates.substr(0, 10), back = dates.substr(11);
    auto field = [](const json& obj, const char* key) -> std::string {
        const auto it = obj.find(key);
        return it != obj.end() && it->is_string() ? it->get<std::string>() : "";
    };
    const auto& search = page.at("flight_search");
    const auto& sample = page.at("listing_sample");
    if (!sample.is_array() || sample.empty() || sample.size() > 5 ||
        field(search, "trip") != "Round trip" || field(search, "results_status") != "loaded" ||
        !search.contains("dates_iso") || search.at("dates_iso") != json::array({out, back}) ||
        !search.contains("lowest_listed_round_trip_usd") || field(args, "operation") != "open" ||
        detail::lowerAscii(field(args, "query")) != "google flights") return {};
    const auto value = field(args, "value");
    static const std::regex route(R"([A-Z]{3} to [A-Z]{3})");
    const auto codes = value.substr(0, 10);
    if (!std::regex_match(codes, route) || (value != codes && value != codes + " " + dates)) return {};
    auto matches = [](const std::string& name, const std::string& code) {
        return name.size() > 4 && name.substr(name.size() - 4) == " " + code;
    };
    if (!matches(field(search, "from"), codes.substr(0, 3)) ||
        !matches(field(search, "to"), codes.substr(7))) return {};

    static const std::regex carrier(R"([A-Za-z0-9][A-Za-z0-9 &'.-]{0,59})");
    static const std::regex clock(R"((?:[1-9]|1[0-2]):[0-5]\d [AP]M)");
    static const std::regex arrival(R"((?:[1-9]|1[0-2]):[0-5]\d [AP]M(?: \((?:-1|\+1|\+2)d\))?)");
    static const std::regex stops(R"(Nonstop|1 stop|[2-9] stops)");
    // A wrong airport chosen by the model must not become a verified answer.
    if (standalone) {
        const auto origin = field(search, "from"), destination = field(search, "to");
        const auto from = text.find("from ") + 5;
        const auto to = text.find(" to ", from);
        const auto source = text.substr(from, to - from);
        if (source != detail::lowerAscii(origin.substr(0, origin.size() - 4)) &&
            source != detail::lowerAscii(codes.substr(0, 3))) return {};
        const auto rest = text.substr(to + 4);
        auto destinationMatches = [&](const std::string& name) {
            if (rest.find(detail::lowerAscii(name)) != 0) return false;
            static const std::regex suffix(R"(^,? (?:for )?[a-z]{3,9} \d)");
            return std::regex_search(rest.substr(name.size()), suffix);
        };
        if (!destinationMatches(destination.substr(0, destination.size() - 4)) &&
            !destinationMatches(codes.substr(7))) return {};
    }
    std::string rows, first, direct, firstStops;
    int previous = 0;
    for (const auto& option : sample) {
        const auto airline = field(option, "airline"), depart = field(option, "depart");
        const auto arrive = field(option, "arrive"), change = field(option, "stops");
        const auto price = option.find("round_trip_usd");
        if (!std::regex_match(airline, carrier) || !std::regex_match(depart, clock) ||
            !std::regex_match(arrive, arrival) || !std::regex_match(change, stops) ||
            price == option.end() || !price->is_number_integer() || *price <= 0 || *price > 999999 ||
            *price < previous || (!previous && *price != search.at("lowest_listed_round_trip_usd"))) return {};
        previous = price->get<int>();
        const auto fare = "$" + std::to_string(previous);
        const auto label = "**" + fare + "** on " + airline + " at " + depart;
        if (first.empty()) {
            first = label;
            firstStops = change;
        }
        if (direct.empty() && change == "Nonstop") direct = label;
        rows += "\n| " + airline + " | " + depart + " | " + arrive + " | " + change + " | " + fare + " |";
    }
    const bool pricesOnly = !standalone && instruction[1].str().find("lowest") == 0;
    const bool wantsDirect = pricesOnly && instruction[1].str().find("nonstop") != std::string::npos;
    if (wantsDirect && direct.empty()) return {};
    auto answer = "**" + codes + " · " + flightDateLabel(out, false) + " to " + flightDateLabel(back, true) +
                  "**\n\nLowest listed round trip was " + first;
    answer += ", " + detail::lowerAscii(firstStops) + ".";
    if (firstStops != "Nonstop" && !direct.empty() && (!pricesOnly || wantsDirect))
        answer += " Lowest nonstop I saw was " + direct + ".";
    if (search.contains("cheapest_pending") && search.at("cheapest_pending") == true)
        answer += " The Cheapest tab was still loading.";
    else if (search.contains("cheapest_tab_from_usd"))
        answer += " The Cheapest tab advertised a lower fare that I haven't verified.";
    if (!pricesOnly)
        answer += "\n\n| Airline | Depart | Arrive | Stops | Round trip |\n|---|---|---|---|---:|" + rows;
    return answer;
}

std::string gridSearchDates(const std::string& request) {
    if (request.size() > 512) return {};
    const auto text = detail::lowerAscii(request);
    const auto explicitDates = newFlightDates(text);
    if (!explicitDates.empty()) return explicitDates;
    if (text.find("date grid") == std::string::npos && !fareCalendar(text)) return {};
    const int nights = requestedStayNights(request);
    std::smatch anchor;
    if (!nights || !departureWindow(text, anchor)) return {};
    // Center a new search on a short inclusive departure range. A range
    // without an explicit year remains a follow-up in the existing grid.
    const bool span = !anchor[1].matched;
    if (span && (!shortDepartureRange(anchor) || !gridRangeComparison(request))) return {};
    static const std::regex year(R"(^,? (20\d\d)\b)");
    static const std::regex other(R"(\b(returning|come back|arrive|instead|start with|keep|unchanged|20\d\d)\b)");
    const auto suffix = anchor.suffix().str();
    std::smatch y;
    if (!std::regex_search(suffix, y, year) || std::regex_search(anchor.prefix().str(), other) ||
        std::regex_search(y.suffix().str(), other)) return {};
    static const std::string months = "janfebmaraprmayjunjulaugsepoctnovdec";
    const auto month = months.find(anchor[span ? 4 : 2].str().substr(0, 3));
    if (month == std::string::npos) return {};
    std::tm date{};
    date.tm_year = std::stoi(y[1]) - 1900;
    date.tm_mon = static_cast<int>(month / 3);
    const int last = std::stoi(anchor[span ? 7 : 3]);
    date.tm_mday = last;
    date.tm_hour = 12;
    date.tm_isdst = -1;
    // Validate the last day before computing the midpoint (Feb 27–30
    // must not turn into a plausible Feb 28 search).
    if (std::mktime(&date) == -1 || date.tm_mday != last) return {};
    if (span) date.tm_mday = (std::stoi(anchor[5]) + last) / 2;
    date.tm_isdst = -1;
    char start[11], end[11];
    if (std::mktime(&date) == -1 ||
        !std::strftime(start, sizeof start, "%Y-%m-%d", &date)) return {};
    date.tm_mday += nights;
    date.tm_isdst = -1;
    if (std::mktime(&date) == -1 || date.tm_year > 199 ||
        !std::strftime(end, sizeof end, "%Y-%m-%d", &date)) return {};
    return std::string(start) + " " + end;
}

// A centered week can move one column and one row while keeping up to
// five requested departures and their returns visible. Never close the
// dialog, change the itinerary or retry an uncertain action.
bool checkCenteredGrid(const std::string& request, const json& prior, const json& params, json& page,
                       const std::function<json(const json&)>& dispatch, const std::function<bool()>& stop) {
    const auto ref = params.value("control", "");
    if (!page.is_object() || !gridButton(ref) || params.value("operation", "") != "click" || !params.contains("_turn") ||
        params.value("app", "") != "app:managedchrome" || gridArrowReference(prior, "Date grid") != ref ||
        page.value("address", "") != ref || pendingGridAnswer(params, page, false).empty() ||
        !gridRangeComparison(request)) return false;
    const auto text = detail::lowerAscii(request);
    static const std::regex restricted(R"(\b(no|not|never|dont|only|just|once|without|avoid|skip|stop|keep|if(?! (?:i|we) can (?:leave|depart|fly out) )|then|after|before|refresh|reload|move|pan|scroll|click|close|select|book|purchase|stay put)\b|n.t\b)");
    std::smatch span;
    if (std::regex_search(comparisonText(request), restricted) || !departureWindow(text, span) ||
        std::stoi(span[7]) - std::stoi(span[5]) > 4) return false;
    const auto dates = gridSearchDates(request);
    if (dates.size() != 21 || prior.at("flight_search").at("dates_iso") !=
        json::array({dates.substr(0, 10), dates.substr(11)})) return false;
    auto label = [&](int pos, int offset) {
        static const char* months[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
        std::tm day{};
        day.tm_year = std::stoi(dates.substr(pos, 4)) - 1900;
        day.tm_mon = std::stoi(dates.substr(pos + 5, 2)) - 1;
        day.tm_mday = std::stoi(dates.substr(pos + 8, 2)) + offset;
        day.tm_hour = 12;
        day.tm_isdst = -1;
        if (std::mktime(&day) == -1) return std::string{};
        return std::string(months[day.tm_mon]) + " " + std::to_string(day.tm_mday);
    };
    for (int i = 0; i <= 2; ++i) {
        if (!page.is_object() || page.value("calendar_status", "") != "loading" ||
            !page.value("confirmed", false) || page.contains("calendar") || page.contains("error") ||
            page.contains("observation_error") || page.contains("unconfirmed_change") ||
            page.contains("not_granted") || page.contains("status") || page.contains("lookup_only") ||
            page.value("app", "") != "app:managedchrome" || !page.contains("visible_date_ranges")) return false;
        const auto& ranges = page.at("visible_date_ranges");
        if (!ranges.is_object() || ranges.value("departures", "") != label(0, i ? -2 : -3) + " to " + label(0, i ? 4 : 3) ||
            ranges.value("returns", "") != label(11, i == 2 ? -2 : -3) + " to " + label(11, i == 2 ? 4 : 3)) return false;
        if (i == 2) {
            page["centered_grid_pending"] = true;
            page.erase("results");
            // A general trip comparison can use individual listings. A request
            // for the calendar itself still ends with an offer, never a switch.
            static const std::regex compare(R"(\b(compare|cheapest|lowest|cheaper)\b)");
            static const std::regex specific(R"(\b(calendar prices|grid prices|prices? (?:from|in) (?:the )?(?:date )?grid|ask|instead|exactly|direct|nonstop|filter|budget|airline|apply|preview|highlight|leave open)\b)");
            if (std::regex_search(text, compare) && !std::regex_search(text, specific) && !stop()) {
                const auto plan = gridListingPlan(request, prior);
                if (!plan.empty()) {
                    const auto& first = plan.at("trips").front();
                    page["listing_search"] = plan.at("route").get<std::string>() + " " +
                        first[0].get<std::string>() + " " + first[1].get<std::string>();
                    page["note"] = pendingListingStep(plan.at("trips"), page, false);
                    return true;
                }
            }
            page["note"] = "No prices after checking both axes. Leave this calendar open and report missing prices.";
            return true;
        }
        // A repaint invalidates the arrow returned during the transition.
        // Read once immediately before input. New prices supersede the pan.
        if (stop()) return false;
        const json read = {{"operation", "controls"}, {"app", "app:managedchrome"}, {"query", "Scroll"},
                           {"_turn", params.at("_turn")}, {"_stay_nights", requestedStayNights(request)}};
        auto controls = dispatch(read);
        page.erase("results");
        if (!controls.is_object() || controls.contains("error") || controls.contains("observation_error") ||
            controls.contains("not_granted") || controls.contains("lookup_only") ||
            controls.value("app", "") != "app:managedchrome") {
            page = std::move(controls);
            return false;
        }
        if (controls.contains("calendar")) {
            page = std::move(controls);
            return false;
        }
        if (!controls.contains("visible_date_ranges") || controls.at("visible_date_ranges") != ranges ||
            controls.value("status", "") != "loading") {
            page = std::move(controls);
            return false;
        }
        const auto arrow = gridArrowReference(controls, i ? "Scroll down" : "Scroll right");
        if (arrow.empty() || stop()) return false;
        const json click = {{"operation", "click"}, {"app", "app:managedchrome"}, {"control", arrow},
                            {"_turn", params.at("_turn")}, {"_stay_nights", requestedStayNights(request)}};
        page = dispatch(click);
        if (!page.is_object() || page.value("address", "") != arrow ||
            page.value("axis", "") != (i ? "return" : "departure")) return false;
    }
    return false;
}

// A stay-length match alone can include cheaper departures outside the
// traveler's window. Only reduce a complete, unambiguous comparison. Use the
// worker's ordered week so month boundaries don't require guessing the year.
static void filterDepartureWindow(json& grid, const std::string& request) {
    if (request.size() > 512 || !grid.is_object() || grid.contains("departure_window") || !grid.contains("nights") ||
        grid.at("nights") != requestedStayNights(request) || !grid.contains("departures") ||
        !grid.at("departures").is_array() || grid.at("departures").size() != 7 ||
        !grid.contains("lowest_first") || !grid.at("lowest_first").is_array() ||
        !grid.contains("visible_pairs") || grid.at("visible_pairs") != grid.at("lowest_first").size()) return;
    const auto text = detail::lowerAscii(request);
    std::smatch match;
    if (!departureWindow(text, match)) return;
    const auto& days = grid.at("departures");
    for (const auto& d : days)
        if (!d.is_string() || std::count(days.begin(), days.end(), d) != 1) return;
    const auto indexOf = [&](int m, int d) {
        const auto label = match[m].str().substr(0, 3) + " " + match[d].str();
        for (int i = 0; i < 7; ++i)
            if (detail::lowerAscii(days[i].get<std::string>()) == label) return i;
        return -1;
    };
    int first, last;
    if (match[1].matched) {
        const int center = indexOf(2, 3), radius = stayNumberValue(match[1]);
        first = center - radius;
        last = center + radius;
    } else {
        first = indexOf(4, 5);
        last = indexOf(match[6].matched ? 6 : 4, 7);
    }
    if (first < 0 || last < 0 || last >= 7) {
        if (shortDepartureRange(match) && (first >= 0 || last >= 0)) {
            grid["offscreen_departure"] = first < 0
                ? match[4].str().substr(0, 3) + " " + match[5].str()
                : match[4].str().substr(0, 3) + " " + match[7].str();
            grid["comparison"] = "A requested departure is outside the visible week. Do not call it pending "
                                 "or claim a cheapest trip across the whole request. Report only matching fares.";
        }
        return;
    }
    if (first > last) return;
    std::map<std::string, bool> wanted;
    for (int i = first; i <= last; ++i) wanted[days[i].get<std::string>()] = false;
    json rows = json::array();
    static const std::regex fare(R"([^0-9]+[0-9,]+, ([A-Z][a-z]{2} \d{1,2}) to [A-Z][a-z]{2} \d{1,2})");
    for (const auto& row : grid.at("lowest_first")) {
        if (!row.is_string() || !std::regex_match(row.get_ref<const std::string&>(), match, fare)) return;
        auto it = wanted.find(match[1].str());
        if (it == wanted.end()) continue;
        if (it->second) return;
        it->second = true;
        rows.push_back(row);
    }
    if (rows.size() != wanted.size()) {
        // A shifted departure week can still have the wrong return week.
        // Preserve all evidence, but explicitly identify gaps in the stay.
        json missing = json::array();
        for (int i = first; i <= last; ++i)
            if (!wanted.at(days[i].get<std::string>())) missing.push_back(days[i]);
        grid["unpriced_requested_departures"] = std::move(missing);
        grid["comparison"] = "Incomplete departure window. Check the return headings too. "
                             "If permitted, use the grid arrows to reveal missing pairs. "
                             "Otherwise report the missing dates and only the lowest verified fare. "
                             "The overall cheapest trip is unknown.";
        return;
    }
    // Keep the worker's duration count separate from the smaller date
    // window. grid_priced_pairs includes trips of every duration.
    grid["grid_stay_matches"] = grid.at("visible_pairs");
    grid["departure_window"] = {days[first], days[last]};
    grid["visible_pairs"] = rows.size();
    grid["lowest_first"] = std::move(rows);
    grid["comparison"] = "Only requested departures are listed. visible_pairs counts this window only. "
                         "grid_stay_matches counts verified stays of this length across the grid. "
                         "For a price comparison, answer now from lowest_first. No click is needed to verify prices.";
}

bool followsWindowArrow(const json& prior, const std::string& control) {
    if (!prior.contains("window_axis") || !prior.contains("suggested_click")) return false;
    const auto& action = prior.at("suggested_click");
    if (!action.contains("control") || !action.at("control").is_string() ||
        !action.contains("app") || action.at("app") != "app:managedchrome" ||
        !action.contains("operation") || action.at("operation") != "click") return false;
    const auto& expected = action.at("control").get_ref<const std::string&>();
    static const std::regex arrow(R"((Scroll (?:right|left|up|down))(?: \[[a-f0-9]{12}\])?)");
    std::smatch match;
    return std::regex_match(expected, match, arrow) && (control == expected || control == match[1].str());
}

std::string suggestedWindowReference(const json& prior, const std::string& label) {
    // The previous tool already fetched the next arrow. Using its exact
    // handle avoids a second accessibility scan for the same model action.
    if (label.find('[') != std::string::npos || prior.contains("error") || prior.contains("not_granted") ||
        prior.contains("observation_error") || prior.contains("lookup_only") ||
        (prior.contains("app") && prior.at("app") != "app:managedchrome") ||
        !followsWindowArrow(prior, label)) return {};
    const auto& ref = prior.at("suggested_click").at("control").get_ref<const std::string&>();
    if (ref == label || (prior.contains("address") && prior.at("address") == ref)) return {};
    const bool horizontal = label == "Scroll right" || label == "Scroll left";
    if (prior.at("window_axis") != (horizontal ? "departure" : "return")) return {};
    return ref;
}

namespace {
bool advancedOneDay(const json& before, const json& after, const std::string& direction) {
    const bool horizontal = direction == "Scroll left" || direction == "Scroll right";
    const bool forward = direction == "Scroll right" || direction == "Scroll down";
    const char* axis = horizontal ? "departure" : "return";
    const char* moving = horizontal ? "departures" : "returns";
    const char* fixed = horizontal ? "returns" : "departures";
    if (!before.contains("calendar") || !after.contains("calendar") || !after.contains("visible_dates") ||
        !after.contains("axis") || after.at("axis") != axis) return false;
    const auto& a = before.at("calendar");
    const auto& b = after.at("calendar");
    for (const auto* key : {moving, fixed}) {
        for (const auto* grid : {&a, &b}) {
            if (!grid->contains(key) || !grid->at(key).is_array() || grid->at(key).size() != 7) return false;
        }
    }
    if (a.at(fixed) != b.at(fixed) || b.at(moving) != after.at("visible_dates") ||
        !a.contains("nights") || !b.contains("nights") || a.at("nights") != b.at("nights")) return false;
    for (const auto* key : {"year", "selected"})
        if (a.contains(key) && b.contains(key) && a.at(key) != b.at(key)) return false;
    for (size_t i = 0; i < 6; ++i)
        if (a.at(moving)[i + forward] != b.at(moving)[i + !forward]) return false;
    return true;
}
}  // namespace

bool finishTripPan(const json& prior, json params, json& result, const std::string& request,
                   const std::function<json(const json&)>& dispatch, const std::function<bool()>& stop) {
    // The model chose the first scroll. A fixed-stay comparison can need
    // several one-day moves. Never cross an axis or a change of direction.
    const auto first = params.value("control", "");
    const auto label = first.substr(0, first.find(" ["));
    json previous = prior;
    json moves = json::array();
    bool filtered = false;
    for (;;) {
        filtered = (!result.contains("calendar") && guideTripWindow(params, result, request, true)) ||
                   filterDesktopObservation(params, result, false, false, request) ||
                   guideTripWindow(params, result, request, true);
        if (!result.contains("confirmed") || result.at("confirmed") != true ||
            !result.contains("address") || result.at("address") != params.at("control")) break;
        moves.push_back(result.at("address"));
        if (!filtered || !result.contains("window_axis") || !result.contains("calendar") || stop()) break;
        auto ref = suggestedWindowReference(result, label);
        if (result.at("suggested_click").at("control").get_ref<const std::string&>().find('[') == std::string::npos) {
            const json read = {{"operation", "controls"}, {"app", "app:managedchrome"},
                               {"query", "Scroll"}, {"_turn", params.at("_turn")},
                               {"_stay_nights", result.at("calendar").at("nights")}};
            const auto fresh = dispatch(read);
            attachWindowArrow(result, fresh);
            if (fresh.contains("error")) result["observation_error"] = fresh.at("error");
            ref = suggestedWindowReference(result, label);
        }
        if (moves.size() >= 4 || ref.empty() || result.contains("unpriced_edge") ||
            previous.contains("unpriced_edge") || !followsWindowArrow(previous, params.at("control")) ||
            !advancedOneDay(previous, result, label) ||
            std::find(moves.begin(), moves.end(), ref) != moves.end() || stop()) break;
        params["control"] = ref;
        previous = std::move(result);
        result = dispatch(params);
    }
    // The worker journal records each individual click. Report only the
    // final page's prices and retain the path for the agent trace.
    if (moves.size() > 1 || (!moves.empty() && result.contains("error")))
        result["confirmed_scrolls"] = std::move(moves);
    return filtered;
}

void settleTripWindow(json& result, const std::string& request, const std::function<json(int)>& read,
                      bool alreadyClosed) {
    if (!result.contains("confirmed") || result.at("confirmed") != true ||
        !result.contains("app") || result.at("app") != "app:managedchrome" ||
        result.contains("suggested_click") || result.contains("error") ||
        result.contains("observation_error") || result.contains("not_granted") ||
        !result.contains("calendar")) return;
    const auto& grid = result.at("calendar");
    if (!grid.contains("partial") || grid.at("partial") != true ||
        !grid.contains("unpriced_requested_departures") || !grid.contains("returns") ||
        !grid.contains("departures") || !grid.contains("nights")) return;
    const int nights = requestedStayNights(request);
    if (!nights || grid.at("nights") != nights) return;

    // A fresh controls read invalidates earlier addresses. Never splice fares
    // across snapshots, even when only one of the requested cells was missing.
    result.erase("results");
    result.erase("total");
    result.erase("more");
    auto fresh = read(nights);
    if (!fresh.contains("app") || fresh.at("app") != "app:managedchrome" ||
        fresh.contains("error") || fresh.contains("observation_error") ||
        fresh.contains("not_granted") || !fresh.contains("calendar")) {
        result["observation_error"] = "Could not verify the remaining grid prices. Only the earlier partial view is available.";
        for (const auto* field : {"error", "observation_error"})
            if (fresh.contains(field) && fresh.at(field).is_string()) {
                result["observation_error"] = fresh.at(field);
                break;
            }
        return;
    }
    auto& next = fresh.at("calendar");
    for (const auto* key : {"nights", "departures", "returns", "selected", "year"}) {
        if (next.contains(key) != grid.contains(key) || (next.contains(key) && next.at(key) != grid.at(key))) {
            result["observation_error"] = "The grid changed during the price check. Read the current controls again.";
            return;
        }
    }
    filterDepartureWindow(next, request);
    if (!next.contains("departure_window")) {
        // The same cells can stay blank indefinitely. A single Cancel and
        // reopen restores the matrix without selecting a fare or refreshing.
        if (!next.contains("unpriced_requested_departures") ||
            next.at("unpriced_requested_departures") != grid.at("unpriced_requested_departures") ||
            !next.contains("lowest_first") || !grid.contains("lowest_first") ||
            next.at("lowest_first") != grid.at("lowest_first")) return;
        static const std::regex restricted(
            R"(\b(stay|leave|keep|close|cancel|dismiss|only|just|without|once|refresh|reload|do not click|don't click|read[- ]only)\b)");
        const auto cancel = gridArrowReference(fresh, "Cancel");
        if (!alreadyClosed && !cancel.empty() && !std::regex_search(detail::lowerAscii(request), restricted)) {
            result["suggested_click"] = {{"operation", "click"}, {"app", "app:managedchrome"}, {"control", cancel}};
            result["note"] = "Both weeks are in view but prices stalled. Use suggested_click to cancel, then read "
                             "Date grid controls and reopen once for the same trip. Do not apply dates or refresh.";
        } else {
            result["note"] = "Both weeks are in view. Missing cells stayed blank on recheck. Report the verified "
                             "requested prices and gaps now. Do not repeat reads or reverse direction.";
        }
        return;
    }
    result["calendar"] = std::move(next);
    result["note"] = "All requested stays are priced in one fresh observation. Compare only lowest_first.";
}

bool filterDesktopObservation(const json& args, json& result, bool gridOnly, bool lookupOnly,
                              const std::string& request) {
    if (!result.is_object()) return false;
    // The listing's day arrows change the search itself. They are not
    // substitutes for scrolling when the price matrix fails to load.
    if (!gridOnly && !lookupOnly && result.contains("app") && result.at("app") == "app:managedchrome" &&
        result.contains("flight_search") && result.at("flight_search").is_object() &&
        gridRangeComparison(request)) {
        const auto& search = result.at("flight_search");
        if (search.contains("results_status") && search.at("results_status") == "error") {
            result.erase("results");
            result.erase("suggested_click");
            // Keep the worker's confirmed action and any independent error
            // (especially a user interrupt). The comparison itself failed.
            if (!result.contains("error") && !result.contains("not_granted") &&
                !result.contains("observation_error")) {
                result["status"] = "error";
                result["error"] = "Google Flights could not load the date grid.";
            }
            return true;
        }
        if (result.contains("results") && result.at("results").is_array()) {
            auto& rows = result.at("results");
            rows.erase(std::remove_if(rows.begin(), rows.end(), [](const json& row) {
                if (!row.contains("address") || !row.at("address").is_string()) return false;
                const auto& ref = row.at("address").get_ref<const std::string&>();
                return listingDayArrow(ref.substr(0, ref.find(" [")));
            }), rows.end());
        }
    }
    // Chrome aliases and implicit reads can resolve to the managed window.
    // Prefer the worker's actual window when supplied.
    if (result.contains("calendar") && (result.contains("app") ? result.at("app") == "app:managedchrome"
                                                             : args.value("app", "") == "app:managedchrome") &&
        !result.contains("not_granted") && !result.contains("error") && !result.contains("observation_error"))
        filterDepartureWindow(result.at("calendar"), request);
    if (!gridOnly && !lookupOnly && preserveGridEdge(args, result, request)) return true;
    // The listing is already visible. A conditional request to compare listings
    // need not reopen a calendar which may still be waiting for prices.
    if (!gridOnly && !lookupOnly && args.value("operation", "") == "controls" &&
        args.value("app", "") == "app:managedchrome" && args.value("query", "") == "arrow" &&
        result.contains("flight_search") && result.at("flight_search").contains("lowest_listed_round_trip_usd") &&
        detail::lowerAscii(request).find("listing") != std::string::npos &&
        (!gridArrowReference(result, "Departure previous day arrow").empty() ||
         !gridArrowReference(result, "Departure next day arrow").empty())) {
        result["note"] = result.value("note", "") +
            " Listings already open. For an allowed adjacent departure comparison use the matching "
            "Departure arrow address here (previous = earlier, next = later). No grid needed.";
    }
    // A single requested pan is complete even if the price service stalls.
    // Do not offer the next axis as a way to fill an empty grid.
    if (args.value("operation", "") == "click" && args.value("app", "") == "app:managedchrome" &&
        args.value("control", "").rfind("Scroll ", 0) == 0 && result.value("confirmed", false) &&
        result.value("calendar_status", "") == "loading" && request.size() <= 512) {
        static const std::regex single(R"(\b(once|(one|1|a) (step|row|column|day))\b)");
        static const std::regex more(R"(\b(then|both|again|repeat|keep going|until|if|another|also)\b)");
        const auto text = detail::lowerAscii(request);
        std::smatch match;
        if (std::regex_search(text, match, single) && !std::regex_search(match.suffix().str(), single) &&
            !std::regex_search(text, more)) {
            result.erase("results");
            result.erase("more");
            result.erase("total");
            result["note"] = "The requested single scroll is complete. Prices are pending. "
                             "Report the visible dates and stop. Do not move either axis again.";
            return true;
        }
    }
    // Dismissing the dialog needs a fresh Cancel reference. Repeating up to
    // 49 fares here can distract the model from the original trip behind it.
    if (args.value("operation", "") == "controls" && args.value("query", "") == "Cancel" &&
        args.value("app", "") == "app:managedchrome" && result.value("app", "") == "app:managedchrome" &&
        result.contains("results") && result["results"].is_array() && !result["results"].empty() &&
        !lookupOnly && !gridOnly) {
        result.erase("calendar");
    }
    // A pending grid already had its bounded wait in the worker. The
    // navigation controls are irrelevant when the view must stay put.
    if (gridOnly && !result.contains("calendar") && args.value("app", "") == "app:managedchrome" &&
        (result.value("calendar_status", "") == "loading" || result.value("status", "") == "loading")) {
        result.erase("results");
        result.erase("total");
        result.erase("more");
        result["note"] = result.contains("visible_date_ranges")
            ? "Report both visible_date_ranges now. The date headings are verified. Only prices are pending. No more tools."
            : "Grid open. No fares visible after waiting. Answer now. No more tools.";
        return true;
    }
    // A loading grid hides the date arrows. For an explicit listing
    // comparison the existing Cancel reference is the useful next step.
    if (!gridOnly && !lookupOnly && args.value("operation", "") == "controls" &&
        result.value("app", "") == "app:managedchrome" && result.value("status", "") == "loading" &&
        !result.contains("calendar") && result.contains("results") && result.at("results").is_array()) {
        const auto text = detail::lowerAscii(request);
        const bool comparison = text.find("compare") != std::string::npos ||
            (text.find("check") != std::string::npos && text.find("cheaper") != std::string::npos);
        if (keepCheaperTripOpen(request) || (comparison && text.find("listing") != std::string::npos &&
            (text.find("grid") != std::string::npos || text.find("calendar") != std::string::npos) &&
            text.find("scroll") == std::string::npos && text.find("leave the grid open") == std::string::npos)) {
            json cancel;
            for (const auto& row : result.at("results")) {
                if (!row.contains("address") || !row.at("address").is_string() ||
                    row.at("address").get_ref<const std::string&>().rfind("Cancel [", 0) != 0) continue;
                if (!cancel.is_null()) return false;
                cancel = row;
            }
            if (!cancel.is_null() && !result.contains("more") && !result.contains("not_granted") &&
                cancel.contains("actions") && cancel.at("actions") == json::array({"click"})) {
                result["results"] = json::array({cancel});
                result["total"] = 1;
                result["note"] = "No grid fares. Cancel closes the grid without changing dates. "
                                 "To compare listings use the suggested click once. Do not repeat controls. "
                                 "If asked to keep the grid open, stop instead.";
                result["suggested_click"] = {{"operation", "click"}, {"app", "app:managedchrome"},
                                             {"control", cancel.at("address")}};
            }
        }
    }
    // A date-grid comparison can start with the button from the launch
    // observation. No second tree scan or automatic click is needed.
    if (!gridOnly && !lookupOnly && args.value("operation", "") == "open" &&
        detail::lowerAscii(args.value("query", "")) == "google flights" &&
        needsGridObservation(args, request) &&
        result.value("app", "") == "app:managedchrome" && result.value("confirmed", false) &&
        result.contains("flight_search") && result.contains("results") &&
        result.at("results").is_array() && result.at("results").size() == 1 &&
        result.at("results")[0].is_object() && gridButton(result.at("results")[0].value("address", "")) &&
        result.at("results")[0].contains("actions") &&
        result.at("results")[0].at("actions") == json::array({"click"})) {
        result["note"] = "Route and dates checked. If the requested trip matches and you need the grid, "
                         "click this Date grid address directly. No controls lookup needed.";
        return true;
    }
    // Keep the answer format beside the live data. Earlier chat turns can
    // contain long explanations and prices for different constraints.
    if (lookupOnly && args.value("operation", "") == "controls" &&
        result.value("app", "") == "app:managedchrome" && result.contains("calendar")) {
        auto& grid = result.at("calendar");
        if (grid.contains("nights") && grid.contains("visible_pairs") &&
            grid.contains("lowest_first") && grid.at("lowest_first").is_array() &&
            grid.at("visible_pairs") == grid.at("lowest_first").size()) {
            result["reply"] = grid.contains("offscreen_departure")
                ? "Report the missing departure as off screen. Compare only visible requested dates. Omit grid totals."
                : grid.contains("departure_window")
                ? "Report requested dates and prices from lowest_first. Include ties. Omit counts unless asked. "
                  "Do not extrapolate from this departure window to the whole grid."
                : "Use only this live list. visible_pairs counts verified stays of this length before any further "
                  "constraints. Include ties and missing coverage. Give counts only if asked.";
        }
        if (grid.contains("matches_by_nights") && grid.contains("lowest_first") &&
            grid.at("lowest_first").is_array() && !grid.at("lowest_first").empty()) {
            filterDepartureDays(grid, request);
            result["reply"] = "For cheapest trips use lowest_by_length when present and apply any extra constraints. "
                              "Unless asked for more, output only one line per length: N nights, $price, departure to return. "
                              "Include ties and missing coverage. Omit runners-up, intro, recap and confirmation.";
        }
    }
    // flight_search is a summary, not a literal button. A successful
    // summary may still carry the empty control search's diagnostic.
    if (args.at("operation") == "controls" && args.value("query", "") == "flight_search" &&
        result.contains("flight_search") && result.contains("results") && result.at("results").empty() &&
        result.value("app", "") == "app:managedchrome" &&
        result.value("note", "").find("Nothing of kind 'control' matches") == 0) {
        result.erase("note");
        result.erase("total");
        result.erase("results");
    }
    if ((gridOnly || (args.at("operation") == "controls" && lookupOnly)) &&
        result.contains("results") && result["results"].is_array()) {
        // Retain visible names, but don't advertise actions or opaque handles.
        bool offeredGrid = false;
        for (auto& row : result["results"]) {
            if (!row.is_object()) continue;
            if (gridOnly && result.value("app", "") == "app:managedchrome" &&
                (args.at("operation") == "controls" ||
                 ((args.at("operation") == "open" || args.at("operation") == "refresh") &&
                  result.value("confirmed", false) && result.contains("flight_search"))) &&
                gridButton(row.value("address", "")) &&
                row.contains("actions") && row.at("actions") == json::array({"click"})) {
                offeredGrid = true;
                continue;
            }
            if (!row.contains("name") && row.contains("address") && row["address"].is_string()) {
                const auto ref = row["address"].get<std::string>();
                row["name"] = ref.substr(0, ref.rfind(" ["));
            }
            row.erase("address");
            row.erase("actions");
        }
        if (!gridOnly) result["lookup_only"] = true;
        else if (offeredGrid && result.contains("flight_search"))
            result["note"] = "Grid closed. This is the button, not the grid. Click its address once now.";
        return true;
    }
    return false;
}

std::string issuedClickReference(const json& page, const std::string& app, const std::string& control) {
    static const std::regex prefix(R"((\[[0-9a-f]{12}\])(?: (.{1,64}))?)");
    std::smatch parts;
    if (!std::regex_match(control, parts, prefix) || !page.contains("app") || page.at("app") != app ||
        !page.contains("results") || !page.at("results").is_array() || page.contains("error")) return {};
    const auto suffix = " " + parts.str(1);
    std::string match;
    for (const auto& row : page.at("results")) {
        if (!row.contains("address") || !row.at("address").is_string()) continue;
        const auto& address = row.at("address").get_ref<const std::string&>();
        if (address.size() <= suffix.size() ||
            address.compare(address.size() - suffix.size(), suffix.size(), suffix) != 0) continue;
        if (!match.empty() || !row.contains("actions") || !row.at("actions").is_array()) return {};
        const auto& actions = row.at("actions");
        if (std::find(actions.begin(), actions.end(), "click") == actions.end()) return {};
        match = address;
    }
    if (parts[2].matched && match != parts.str(2) + suffix) return {};
    return match;
}

bool normalizeManagedClick(const json& page, json& args) {
    if (!args.is_object() || args.value("operation", "") != "click" ||
        args.contains("value") || args.contains("offset") || page.contains("lookup_only") ||
        page.contains("not_granted") || page.contains("observation_error")) return false;
    const auto app = args.value("app", "");
    if (!app.empty() && app != "app:managedchrome" && app != "Managed Chrome") return false;
    const auto query = args.value("query", "");
    const auto control = args.value("control", "");
    if (!query.empty() && !control.empty()) return false;
    const auto& label = query.empty() ? control : query;
    const auto pos = label.rfind(" [");
    if (pos == std::string::npos || pos == 0 || pos > 64 ||
        issuedClickReference(page, "app:managedchrome", label.substr(pos + 1)) != label) return false;
    args["app"] = "app:managedchrome";
    args["control"] = label;
    args.erase("query");
    return true;
}

json clickNamedTab(const std::string& app, const std::string& tab,
                   const std::function<json(const json&)>& dispatch,
                   const std::string& expectedLabel, bool verifyOnly) {
    const json missing = {{"status", "error"}, {"error", "No unique enabled tab."}};
    auto page = dispatch({{"operation", "controls"}, {"app", app}, {"query", tab}});
    if (page.contains("error")) return page;
    const auto owner = detail::lowerAscii(app);
    if (!page.is_object() || page["app"] != "app:" + owner || !page["results"].is_array() ||
        page["total"] != page["results"].size() || (page.contains("more") && page["more"] != false)) return missing;
    static const std::regex suffix(R"( \[[0-9a-f]{12}\])");
    std::string ref;
    bool selected = false;
    for (auto& row : page["results"]) {
        if (!row.is_object() || !row["name"].is_string() || !row["properties"].is_object()) return missing;
        const auto name = row["name"].get<std::string>();
        auto& props = row["properties"];
        const bool mode = app == "Claude";
        const bool status = mode && tab == "Code" && name == "Code, awaiting your input";
        if ((!status && detail::lowerAscii(name) != detail::lowerAscii(tab)) ||
            props["role"] != (mode ? "radio button" : "tab")) continue;
        if (!ref.empty() || props["app"] != owner || props["enabled"] != true ||
            !props["selected"].is_boolean() || !row["address"].is_string()) return missing;
        ref = row["address"].get<std::string>();
        if (ref.find(name) != 0 || !std::regex_match(ref.substr(name.size()), suffix)) return missing;
        selected = props["selected"];
        const auto& actions = row["actions"];
        if (!selected && (!actions.is_array() || std::find(actions.begin(), actions.end(), "click") == actions.end()))
            return missing;
    }
    if (ref.empty()) return missing;
    if (verifyOnly && !selected)
        return {{"status", "error"}, {"error", "Tab selection was not verified."}};
    auto checkLabel = [&](json receipt) {
        if (expectedLabel.empty()) return receipt;
        // This observation can fail independently of a verified selection.
        // Never turn a missed label into another click.
        auto read = dispatch({{"operation", "controls"}, {"app", page["app"]},
                              {"_selected_control", ref}, {"query", expectedLabel},
                              {"_reveal_selected", selected}});
        if (read.contains("error") &&
            (desktopInputError(read.at("error")) || read.at("error") == kWindowsPromptBlocked)) return read;
        // Reading a selected tab in the background is not enough to say
        // it opened. Losing focus after a click must also stop the route.
        const bool bound = read.is_object() && !read.contains("error") &&
                           !read.contains("unconfirmed_change") &&
                           read["app"] == page["app"] && read["control"] == ref;
        // Older workers prove focus through a stable label alone.
        const bool seen = bound && read["visible_label"] == expectedLabel;
        if (!bound || (read.contains("foreground_selected") ? read["foreground_selected"] != true : !seen)) {
            json failure = {{"status", "error"}, {"error", "Tab selection was not verified."}};
            if (!selected || read.contains("unconfirmed_change")) failure["unconfirmed_change"] = true;
            return failure;
        }
        if (seen) receipt["visible_label"] = expectedLabel;
        return receipt;
    };
    // A selected tab can still be hidden behind another application. The
    // label check already verifies focus. Without a label, ask for
    // foreground and selection evidence bound to the same live reference.
    if (selected && expectedLabel.empty()) {
        auto current = dispatch({{"operation", "controls"}, {"app", page["app"]}, {"query", tab},
                                 {"_selected_control", ref}, {"_reveal_selected", true}, {"_selection_only", true}});
        if (current.contains("error")) return current;
        if (!current.is_object() || current["app"] != page["app"] || current["control"] != ref ||
            current["foreground_selected"] != true || current.contains("unconfirmed_change"))
            return {{"status", "error"}, {"error", "Tab selection was not verified."}};
    }
    if (selected) return checkLabel({{"action", "controls"}, {"confirmed", true}, {"already_selected", true},
                                     {"now", "selected"}, {"address", ref}});
    auto result = dispatch({{"operation", "click"}, {"app", page["app"]}, {"control", ref}});
    if (result.contains("error")) return result;
    if (!result.is_object() || result.contains("unconfirmed_change") || result["action"] != "click" ||
        result["address"] != ref || result["confirmed"] != true || result["now"] != "selected")
        return {{"status", "error"}, {"unconfirmed_change", true}, {"error", "Tab selection was not verified."}};
    result.erase("visible_label");
    return checkLabel(std::move(result));
}

json searchWindowsSettings(const std::string& topic, const std::function<json(const json&)>& dispatch) {
    const json missing = {{"status", "error"}, {"error", "Could not identify the Settings search box."}};
    if (topic.empty()) return missing;
    auto opened = dispatch({{"operation", "open"}, {"query", "Settings"}});
    if (opened.contains("error")) return opened;
    if (!opened.is_object() || opened["address"] != "app:systemsettings" || opened["confirmed"] != true)
        return missing;
    auto page = dispatch({{"operation", "controls"}, {"app", "app:systemsettings"}, {"query", "Search box"}});
    if (page.contains("error")) return page;
    if (!page.is_object() || page["app"] != "app:systemsettings" || page["total"] != 1 ||
        !page["results"].is_array() || page["results"].size() != 1 || page.value("more", false)) return missing;
    auto& field = page["results"][0];
    if (!field.is_object() || !field["properties"].is_object() || !field["address"].is_string() ||
        field["properties"]["settings_search"] != true || field["properties"]["enabled"] != true ||
        field["properties"]["app"] != "systemsettings" || !field["actions"].is_array() ||
        std::find(field["actions"].begin(), field["actions"].end(), "type") == field["actions"].end())
        return missing;
    auto result = dispatch({{"operation", "type"}, {"app", page["app"]}, {"control", field["address"]}, {"value", topic}});
    if (result.contains("error")) return result;
    if (!result.is_object() || result["address"] != field["address"] || result["confirmed"] != true ||
        result["action"] != "type" || result["now"] != topic || !result["suggestions"].is_array() ||
        (result["suggestions"].empty() != (result["no_results"] == true)))
        return {{"status", "error"}, {"error", "Search suggestions not verified."}};
    return result;
}

TabRoute integerRoute(const std::string& request) {
    if (request.size() > 128 || request.find_first_of("\r\n") != std::string::npos) return {};
    static const std::regex set(
        R"(^(?:please )?in ([a-z][a-z0-9 +.-]{0,39}?),? (?:please )?set ([a-z][a-z0-9-]*(?: [a-z0-9-]+){0,4}) to (0|[1-9][0-9]{0,2})[.!]?$)",
        std::regex::icase);
    static const std::regex compound(
        R"(\b(and|then|or|if|unless|not|never|without|instead|before|after|only|don't|click|press|open|set|save|from|to|except)\b)",
        std::regex::icase);
    std::smatch m;
    if (!std::regex_match(request, m, set) || m.length(2) > 40 ||
        request.find("  ") != std::string::npos) return {};
    const auto app = m.str(1), label = m.str(2);
    if (std::regex_search(app, compound) || std::regex_search(label, compound)) return {};
    TabRoute route;
    route.integer = true;
    route.steps.push_back({app, label, m.str(3)});
    route.query = app + " " + label + " = " + m.str(3);
    return route;
}

json adjustInteger(const TabRoute& route, const std::function<json(const json&)>& dispatch) {
    if (!route.integer || route.steps.size() != 1)
        return {{"status","error"},{"error","Invalid numeric setting."}};
    const auto& step = route.steps.front();
    auto result = clickWindowLabel(step.app, step.tab, [&](json action) {
        if (action.at("operation") == "click") action["_number_target"] = step.expected;
        else if (action.at("operation") == "controls") action["_number_field"] = true;
        return dispatch(action);
    });
    if (result.contains("error")) return result;
    if (!result.contains("verified_number") || result["verified_number"] != step.expected)
        return {{"status","error"},{"unconfirmed_change",true},{"error","Numeric value not verified."}};
    return result;
}

// Keep the app, root command, final item and receipt bound to this turn.
// Only a category between those endpoints can come from the planner.
TabRoute menuRoute(const std::string& request) {
    TabRoute route;
    if (request.size() > 260 || request.find_first_of("\r\n") != std::string::npos) return {};
    static const std::regex scope(
        R"(^(?:please )?in ([a-z][a-z0-9 +.-]{0,39}), (.+)$)", std::regex::icase);
    static const std::regex command(
        R"(^(?:please )?use the menus? to (add|insert) (?:an? )?([a-z][a-z0-9 -]{0,30})[.!]?$)", std::regex::icase);
    static const std::regex path(
        R"(^(?:please )?(?:click|choose|select) (.+) and (?:check if|verify that) ([a-z0-9][a-z0-9 &-]{0,47}) (?:appears|is visible)[.?!]?$)", std::regex::icase);
    static const std::regex barePath(
        R"(^(?:please )?(?:click|choose|select) ([a-z0-9][a-z0-9 &>-]*>[a-z0-9 &>-]+?)[.!]?$)", std::regex::icase);
    static const std::regex compound(R"(\b(and|then|or|before|after|instead|without|except|not|don't|never|followed|with|using|via)\b)", std::regex::icase);
    std::smatch m;
    // Speech often loses the comma after the app. Only consume a complete
    // path ending in an explicit selection. Never infer extra steps.
    static const std::regex spoken(
        R"(^(?:please )?in ([a-z][a-z0-9 +.-]{0,39}?),? (?:please )?open (.+?)[.!]?$)", std::regex::icase);
    const bool verbal = std::regex_match(request, m, spoken);
    // A named addition supplies both endpoints. Only the intervening
    // category is model-selected. Keep qualifiers on the general agent path.
    static const std::regex addition(
        R"(^(?:please )?in ([a-z][a-z0-9 +.-]{0,39}?),? (?:please )?add (?:an? )?([a-z][a-z0-9-]*(?: [a-z0-9-]+){0,3}) (modifier|effect|filter)[.!]?$)",
        std::regex::icase);
    static const std::regex trailingApp(
        R"(^(?:please )?add (?:an? )?([a-z][a-z0-9-]*(?: [a-z0-9-]+){0,3}) (modifier|effect|filter) in ([a-z][a-z0-9 +.-]{0,39}?)[.!]?$)",
        std::regex::icase);
    const bool leading = !verbal && std::regex_match(request, m, addition);
    const bool trailing = !verbal && !leading && std::regex_match(request, m, trailingApp);
    if (!verbal && !leading && !trailing && !std::regex_match(request, m, scope)) return {};
    const auto app = detail::trim(m.str(trailing ? 3 : 1)), words = m.str(2);
    std::vector<std::string> labels;
    std::string receipt;
    if (verbal) {
        static const std::regex separator(R"(,? (?:and )?then )", std::regex::icase);
        static const std::regex finalChoice(R"(^(?:choose|select|click) (.+)$)", std::regex::icase);
        static const std::regex mixed(
            R"(\b(if|unless|only|except|instead|never|not|without|again|twice|once|choose|select|click|open|type|press|drag|hover|wait|please|do|cancel)\b)",
            std::regex::icase);
        const std::sregex_token_iterator end;
        for (std::sregex_token_iterator it(words.begin(), words.end(), separator, -1); it != end; ++it)
            labels.push_back(detail::trim(it->str()));
        if (labels.size() < 2 || labels.size() > 4 ||
            !std::regex_match(labels.back(), m, finalChoice)) return {};
        labels.back() = detail::trim(m.str(1));
        for (const auto& label : labels)
            if (std::regex_search(label, mixed)) return {};
    } else if (leading || trailing) {
        auto kind = detail::lowerAscii(m.str(trailing ? 2 : 3));
        auto name = m.str(trailing ? 1 : 2);
        static const std::regex qualifier(
            R"(\b(if|unless|only|again|twice|once|do|skip|avoid|no|then|to|from|in|on|add|remove|delete|cancel|please|save)\b)",
            std::regex::icase);
        if (std::regex_search(name, qualifier) || std::regex_search(app, qualifier)) return {};
        kind.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(kind.front())));
        name.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(name.front())));
        labels = {"Add " + kind, name};
        route.namedAddition = true;
        route.inferCategory = true;
    } else if (std::regex_match(words, m, command)) {
        labels = {detail::lowerAscii(m.str(1)), detail::trim(m.str(2))};
        for (auto& s : labels) s.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(s.front())));
        receipt = labels.front() + " " + labels.back();
        route.inferCategory = true;
    } else if (std::regex_match(words, m, path) || std::regex_match(words, m, barePath)) {
        if (m.size() > 2) receipt = detail::trim(m.str(2));
        std::istringstream input(m.str(1));
        for (std::string item; std::getline(input, item, '>');) labels.push_back(detail::trim(item));
        if (labels.size() < 2 || labels.size() > 4 || m.str(1).back() == '>') return {};
    } else return {};
    static const std::regex literal(R"([A-Za-z0-9][A-Za-z0-9 &-]{0,47})");
    std::set<std::string> seen{detail::lowerAscii(receipt)};
    if (std::regex_search(receipt, compound) || std::regex_search(app, compound)) return {};
    // Without an explicit outcome, require the clicked label to appear
    // at a different location after the menu item disappears.
    if (receipt.empty()) receipt = labels.back();
    route.menu = true;
    route.query = app + " ";
    for (size_t i = 0; i < labels.size(); ++i) {
        const auto& label = labels[i];
        if (!std::regex_match(label, literal) || std::regex_search(label, compound) ||
            !seen.insert(detail::lowerAscii(label)).second) return {};
        if (i) route.query += " > ";
        route.query += label;
        route.steps.push_back({app, label, i+1 < labels.size() ? labels[i+1] : receipt});
    }
    return route;
}

TabRoute bindMenu(TabRoute route, const std::string& proposed) {
    if (!route.menu || proposed.size() > 260) return {};
    if (proposed == route.query) return route;
    if (!route.inferCategory || route.steps.size() != 2) return {};
    const auto root = route.steps.front(), leaf = route.steps.back();
    const auto prefix = root.app + " " + root.tab + " > ", suffix = " > " + leaf.tab;
    if (proposed.size() <= prefix.size()+suffix.size() || proposed.find(prefix) != 0 ||
        proposed.compare(proposed.size()-suffix.size(), suffix.size(), suffix) != 0) return {};
    const auto category = proposed.substr(prefix.size(), proposed.size()-prefix.size()-suffix.size());
    static const std::regex name(R"([A-Za-z][A-Za-z0-9-]{0,23}(?: [A-Za-z0-9-]{1,23})?)");
    if (!std::regex_match(category, name) || category.size() > 47 ||
        detail::lowerAscii(category) == detail::lowerAscii(root.tab) ||
        detail::lowerAscii(category) == detail::lowerAscii(leaf.tab)) return {};
    route.steps.front().expected = category;
    route.steps.insert(route.steps.begin()+1, NavigationStep{root.app, category, leaf.tab});
    route.query = proposed;
    return route;
}

json navigateMenu(const std::vector<NavigationStep>& steps, const std::function<json(const json&)>& dispatch,
                  bool inferCategory, bool namedAddition) {
    if (steps.size() < 2 || steps.size() > (inferCategory ? 3u : 4u))
        return {{"status", "error"}, {"error", "Invalid menu length."}};
    std::string path = steps.front().app + " ";
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto& step = steps[i];
        if (step.app.empty() || step.app != steps.front().app || step.tab.empty() || step.expected.empty() ||
            (i+1 < steps.size() && step.expected != steps[i+1].tab))
            return {{"status", "error"}, {"error", "Inconsistent menu path."}};
        if (i) path += " > ";
        path += step.tab;
    }
    json done = json::array();
    bool openedPanel = false;
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto& step = steps[i];
        bool attempted = false;
        const bool selection = i + 1 == steps.size() && step.tab == step.expected;
        auto perform = [&](json action) {
            if (i == 0 && action.at("operation") == "controls") action["_menu_root"] = true;
            if (action.at("operation") == "click") {
                attempted = true;
                action["_expected_label"] = step.expected;
                if (namedAddition && inferCategory && i == 0 && steps.size() == 3)
                    action["_direct_menu_item"] = steps.back().tab;
                if (selection) action["_menu_selection"] = true;
                if (inferCategory && i == 1 && steps.size() == 3) action["_menu_category"] = true;
            }
            return dispatch(action);
        };
        auto result = clickWindowLabel(step.app, step.tab, perform);
        // Only a clean miss can trigger discovery. An ambiguous result, a
        // lost window or any attempted menu click ends the operation.
        if (i == 0 && namedAddition && inferCategory && !attempted &&
            (step.tab == "Add Modifier" || step.tab == "Add Effect" || step.tab == "Add Filter") &&
            result.value("error", "") == "Exact screenshot label not found.") {
            const auto panel = "panel for " + detail::lowerAscii(step.tab.substr(4));
            bool panelClick = false;
            auto tab = clickWindowLabel(step.app, panel, [&](json action) {
                if (action.at("operation") == "click") {
                    panelClick = true;
                    action["_expected_label"] = step.tab;
                }
                return dispatch(action);
            }, true);
            if (tab.contains("error") || !panelClick || tab.value("visible_label", "") != step.tab) {
                if (!tab.contains("error")) tab = {{"status","error"},{"error","Panel not verified."}};
                tab["menu_query"] = path;
                tab["verified_steps"] = done;
                tab["menu_click_attempted"] = false;
                tab["panel_attempted"] = panelClick;
                return tab;
            }
            openedPanel = true;
            result = clickWindowLabel(step.app, step.tab, perform);
        }
        // A menu can open a submenu under the pointer. Prefer a verified
        // direct item over a predicted category, and report the actual path.
        if (namedAddition && inferCategory && i == 0 && steps.size() == 3 &&
            !result.contains("error") && result.value("action","") == "click" &&
            result.value("visible_label","") == steps.back().tab) {
            path = step.app + " " + step.tab + " > " + steps.back().tab;
            done.push_back({{"app",step.app}, {"tab",step.tab}, {"visible_label",steps.back().tab}});
            ++i;
            continue;
        }
        if (result.contains("error") || result.value("action","") != "click" ||
            (selection && !result.value("selection_relocated", false)) ||
            detail::lowerAscii(result.value("visible_label","")) != detail::lowerAscii(step.expected)) {
            if (!result.contains("error"))
                result = {{"status","error"}, {"error","Menu transition not confirmed."}};
            if (openedPanel) result["opened_panel"] = true;
            result["menu_click_attempted"] = attempted;
            result["menu_query"] = path;
            result["verified_steps"] = done;
            return result;
        }
        done.push_back({{"app",step.app}, {"tab",step.tab}, {"visible_label",step.expected}});
    }
    json receipt = {{"confirmed",true}, {"menu_query",path}, {"verified_steps",done}};
    if (openedPanel) receipt["opened_panel"] = true;
    return receipt;
}

json navigateTabs(const std::vector<NavigationStep>& steps, const std::function<json(const json&)>& dispatch,
                  const json& verified) {
    const bool resuming = !verified.is_null();
    json done = resuming ? verified : json::array();
    if (!done.is_array() || done.size() >= steps.size())
        return {{"status","error"}, {"error","Invalid navigation checkpoint."}};
    // Only input sent in this invocation belongs on its receipt. A resumed
    // route can have verified steps before this turn has touched anything.
    bool acted = false;
    for (size_t i = done.size(); i < steps.size(); ++i) {
        const auto& step = steps[i];
        // Resolve the interrupted tab again. Only subsequent steps may click.
        auto result = clickNamedTab(step.app, step.tab, dispatch, step.expected,
                                    resuming && i == verified.size());
        if (result.contains("error")) {
            if (acted) {
                result.erase("executed");  // only the last click was refused
                result["acted"] = true;
            }
            result["verified_steps"] = done;
            return result;
        }
        acted = acted || !result.value("already_selected", false);
        if (!step.expected.empty() && result.value("visible_label", "") != step.expected)
            return {{"status", "error"}, {"error", "Selected tab but could not verify label."},
                    {"acted", acted}, {"verified_steps", done}};
        done.push_back({{"app", step.app}, {"tab", step.tab}, {"visible_label", step.expected},
                        {"already_selected", result.value("already_selected", false)}});
    }
    return {{"confirmed", true}, {"acted", acted}, {"verified_steps", done}};
}

json clickWindowLabel(const std::string& app, const std::string& label,
                      const std::function<json(const json&)>& dispatch, bool icon,
                      const std::string& desired) {
    const auto page = dispatch({{"operation", "controls"}, {"app", app}, {"query", (icon ? "visual icon " : "visual label ") + label}});
    if (page.contains("error")) return page;
    const bool settings = app == "Settings";
    auto owner = settings ? "systemsettings" : app == "Paint" ? "mspaint" :
                       app == "Clock" ? "time" : app == "Calculator" ? "calculatorapp" : detail::lowerAscii(app);
    // The installed display name often differs from the process key.
    // Bind the worker's unique inventory match to both page and row.
    if (page.contains("resolved_app")) {
        const auto& match = page.at("resolved_app");
        auto compact = app;
        compact.erase(std::remove(compact.begin(), compact.end(), ' '), compact.end());
        static const std::regex address(R"(app:[a-zA-Z0-9_.+-]+)");
        if (!match.is_object() || !match.contains("name") || !match.at("name").is_string() ||
            (detail::lowerAscii(match.at("name").get<std::string>()) != detail::lowerAscii(app) &&
             detail::lowerAscii(match.at("name").get<std::string>()) != detail::lowerAscii(compact)) ||
            !match.contains("address") || !match.at("address").is_string() ||
            !std::regex_match(match.at("address").get<std::string>(), address) ||
            (settings && match.at("address") != "app:systemsettings"))
            return {{"status", "error"}, {"error", "Window identity did not match the requested app."}};
        owner = match.at("address").get<std::string>().substr(4);
    }
    if (!icon && page.is_object() && page.contains("app") && page.at("app") == "app:" + owner &&
        page.contains("total") && page.at("total") == 0 && page.contains("results") &&
        page.at("results") == json::array() && (!page.contains("more") || page.at("more") == false))
        return {{"status", "error"}, {"error", "Exact screenshot label not found."}};
    const json missing = {{"status", "error"}, {"error", icon ? "No unique clickable icon in the window image." : settings ?
        "No unique clickable Settings section in the window image." : "No unique clickable label in the window image."}};
    if (!page.is_object() || !page.contains("app") || page.at("app") != "app:" + owner ||
        !page.contains("total") || page.at("total") != 1 || (page.contains("more") && page.at("more") != false) ||
        !page.contains("results") || !page.at("results").is_array() || page.at("results").size() != 1) return missing;
    const auto& row = page.at("results").front();
    if (!row.is_object() || !row.contains("properties") || !row.at("properties").is_object() ||
        !row.contains("name") || !row.at("name").is_string() ||
        !row.contains("address") || !row.at("address").is_string()) return missing;
    const auto found = detail::lowerAscii(row.at("name").get<std::string>());
    const auto wanted = detail::lowerAscii(label);
    if (icon && wanted.find("tool palette ") == 0) {
        // Only the location is inferred. Keep the exact requested name and
        // require the address below to carry the same concrete region.
        const auto tool = wanted.substr(std::string("tool palette ").size());
        if (tool.empty() || (found != "left sidebar " + tool && found != "right sidebar " + tool &&
                             found != "top toolbar " + tool)) return missing;
    } else if (found != wanted) return missing;
    const auto& props = row.at("properties");
    if (!props.contains("source") || props.at("source") != "window image" ||
        !props.contains("role") || props.at("role") != (icon ? "visual icon" : "visible text") ||
        !props.contains("enabled") || props.at("enabled") != true ||
        !props.contains("app") || props.at("app") != owner) return missing;
    const auto ref = row.at("address").get<std::string>();
    const auto prefix = row.at("name").get<std::string>() + " ";
    static const std::regex id(R"(\[[a-f0-9]{12}\])");
    if (ref.find(prefix) != 0 || !std::regex_match(ref.substr(prefix.size()), id)) return missing;

    if (!desired.empty()) {
        if ((desired != "on" && desired != "off") || icon || props.contains("selected") ||
            !props.contains("checked") || !props.at("checked").is_boolean())
            return {{"status", "error"}, {"error", "Checkbox state unavailable. No click sent."}};
        if (props.at("checked") == (desired == "on"))
            return {{"confirmed", true}, {"action", "controls"}, {"already_selected", true},
                    {"address", ref}, {"now", desired}};
    }
    if (props.contains("selected") && props.at("selected") == true) {
        if (row.contains("actions") && row.at("actions") != json::array()) return missing;
        json selected = {{"confirmed", true}, {"action", "controls"}, {"already_selected", true}, {"address", ref}};
        if (icon && wanted.find("tool palette ") == 0)
            selected["palette_tool"] = wanted.substr(std::string("tool palette ").size());
        return selected;
    }
    if (!row.contains("actions") || row.at("actions") != json::array({"click"})) return missing;
    auto result = dispatch({{"operation", "click"}, {"app", page.at("app")}, {"control", ref}, {"_image_request", true}});
    if (result.contains("error")) return result;
    // A hover can verify the active tool after the initial image lookup.
    // Retain the read-only receipt and never describe it as a delivered click.
    if (icon && wanted.find("tool palette ") == 0 && result.is_object() &&
        !result.contains("unconfirmed_change") && result["action"] == "controls" &&
        result["address"] == ref && result["confirmed"] == true &&
        result["already_selected"] == true && result["now"] == "selected") {
        result["palette_tool"] = wanted.substr(std::string("tool palette ").size());
        return result;
    }
    if (!result.is_object() || result.contains("unconfirmed_change") ||
        !result.contains("action") || result.at("action") != "click" ||
        !result.contains("address") || result.at("address") != ref ||
        !result.contains("confirmed") || result.at("confirmed") != true ||
        (!desired.empty() && (!result.contains("now") || result.at("now") != desired)) ||
        (settings && (!result.contains("navigation_selected") || result.at("navigation_selected") != true)))
        return {{"status", "error"}, {"unconfirmed_change", true},
                {"error", settings ? "Settings selection was not verified." : "Visual selection was not verified."}};
    if (icon) {
        result.erase("navigation_open");
        if (app == "Clock" && (label == "navigation menu" || label == "three-line navigation menu" ||
                               label == "three line navigation menu")) {
            auto state = dispatch({{"operation", "controls"}, {"app", app}, {"query", "clock navigation"}});
            if (state.is_object() && !state.contains("error") && state["app"] == "app:time" &&
                state["navigation_open"].is_boolean() && state["section"].is_string())
                result["navigation_open"] = state["navigation_open"];
        }
    }
    // The address above is bound to the concrete region, not the abstract
    // query. Preserve the verified name for the turn's direct answer.
    if (icon && wanted.find("tool palette ") == 0)
        result["palette_tool"] = wanted.substr(std::string("tool palette ").size());
    // Carry the single measured region through live and persisted activity.
    result["results"] = page.at("results");
    return result;
}

std::string clockClickText(const std::string& request) {
    auto text = detail::lowerAscii(detail::trim(request));
    if (text.find("screenshot") == std::string::npos) return text;
    static const std::regex prefix(
        R"(^(?:please |can you |could you )?use (?:a |the )?(?:screenshot of (?:the )?(?:windows )?clock(?: app| window)?|(?:windows )?clock(?: app| window)? screenshot) to click (?:on )?)");
    return std::regex_replace(text, prefix, "in clock, click ", std::regex_constants::format_first_only);
}

ClockRequest clockRequest(const std::string& request) {
    if (request.size() > 180 || detail::lowerAscii(request).find("clock") == std::string::npos) return {};
    static const std::regex apostrophe(R"(\xE2\x80\x99)");
    auto text = std::regex_replace(clockClickText(request), apostrophe, "'");
    // An explicit question about the running state can be answered from
    // the final selection read. Never consume a second action or a question
    // about a different section. Navigation does not imply launching an app.
    static const std::regex question(
        R"([.,]? (?:and )?(?:(?:tell me|check|see) (?:if|whether) (?:it's|it is|the stopwatch is)|is (?:it|the stopwatch)) running[.?]?)"
        R"((?: (?:(?:don't|do not) start or reset it|leave it as it is|leave it alone|don't change anything)[.!]?)?$)");
    std::smatch match;
    const bool asksRunning = std::regex_search(text, match, question);
    if (asksRunning) text.resize(static_cast<size_t>(match.position()));
    static const std::regex open(
        R"(^(?:please |can you |could you )?open (?:the )?(?:windows )?clock(?: app)?(?: and |, )(?:show me|go to|switch to|select|open) (?:the )?(world clock|timer|alarm|stopwatch)(?: tab| section)?[.?!]?$)");
    static const std::regex action(
        R"(^(?:please |can you |could you )?(in (?:the )?(?:windows )?clock(?: app)?,? )?(?:click(?: on)?|select|go to|switch to|open|show me) (?:the )?(navigation menu|world clock|timer|alarm|stopwatch)(?: tab| section)?( in (?:the )?(?:windows )?clock(?: app)?)?(?: (?:with|using) (?:the |your )?mouse)?[.?!]?$)");
    const bool openFirst = std::regex_match(text, match, open);
    if (!openFirst && (!std::regex_match(text, match, action) || match[1].matched == match[3].matched)) return {};
    auto section = match[openFirst ? 1 : 2].str();
    if (asksRunning && section != "stopwatch") return {};
    section[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(section[0])));
    return {section, openFirst, section == "Stopwatch" && (openFirst || asksRunning)};
}

json navigateClock(const std::string& section, const std::function<json(const json&)>& dispatch,
                   bool openFirst, const std::string& visible) {
    const json failed = {{"status", "error"}, {"error", "Clock navigation was not verified."}};
    if (openFirst) {
        const auto launched = dispatch({{"operation", "open"}, {"query", "Clock"}});
        if (launched.contains("error")) return launched;
        if (!launched.is_object() || !launched.value("confirmed", false) || launched.contains("unconfirmed_change") ||
            launched.value("address", "app:time") != "app:time") return failed;
    }
    const bool menu = section == "Navigation menu";
    auto read = [&]() {
        return dispatch({{"operation", "controls"}, {"app", "Clock"}, {"query", "clock navigation"}});
    };
    auto valid = [](json& state) {
        return state.is_object() && !state.contains("error") && state["app"] == "app:time" &&
               state["navigation_open"].is_boolean() && state["section"].is_string();
    };
    auto state = read();
    if (!valid(state)) return state.contains("error") ? state : failed;
    auto observed = [&](json result) {
        if (section == "Stopwatch" && state.contains("stopwatch_running") && state.at("stopwatch_running").is_boolean())
            result["stopwatch_running"] = state.at("stopwatch_running");
        if (visible.empty()) return result;
        auto image = dispatch({{"operation", "controls"}, {"app", "Clock"},
                               {"query", "visual question Is the " + visible +
                                         " visible? Answer only yes, no or unsure."}});
        if (!image.is_object() || image.contains("error") || image["app"] != "app:time" ||
            image["source"] != "local vision" || !image["observation"].is_string()) return result;
        auto value = detail::lowerAscii(detail::trim(image["observation"].get<std::string>()));
        if (!value.empty() && value.back() == '.') value.pop_back();
        if (value != "yes" && value != "no") return result;
        auto after = read();
        if (valid(after) && after["section"] == section) result["visible"] = value == "yes";
        return result;
    };
    if (menu ? state["navigation_open"] == true : state["section"] == section)
        return observed({{"action", "controls"}, {"confirmed", true}, {"already_selected", true}, {"clock_section", section}});

    // Only poll observations during transitions. Repeating a toggle would close the pane.
    auto verify = [&](bool pane) {
        for (int i = 0; i < 4; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(i ? 100 : 55));
            auto next = read();
            if (valid(next) && (pane ? next["navigation_open"] == true : next["section"] == section)) {
                state = std::move(next);
                return true;
            }
            if (next.contains("error") && next["error"] != "Clock navigation is not stable.") break;
        }
        return false;
    };
    if (state["navigation_open"] == false) {
        auto page = dispatch({{"operation", "controls"}, {"app", "Clock"}, {"query", "Toggle navigation"}});
        if (page.contains("error")) return page;
        if (!page.is_object() || page["app"] != "app:time" || page["total"] != 1 ||
            !page["results"].is_array() || page["results"].size() != 1) return failed;
        auto& row = page["results"][0];
        if (!row.is_object() || row["name"] != "Toggle navigation" || !row["address"].is_string() ||
            !row["properties"].is_object() || row["properties"]["role"] != "button" ||
            row["properties"]["enabled"] != true || row["properties"]["app"] != "time" ||
            !row["actions"].is_array() || std::find(row["actions"].begin(), row["actions"].end(), "click") == row["actions"].end())
            return failed;
        static const std::regex toggle(R"(Toggle navigation \[[a-f0-9]{12}\])");
        if (!std::regex_match(row["address"].get<std::string>(), toggle)) return failed;
        auto click = dispatch({{"operation", "click"}, {"app", "app:time"}, {"control", row["address"]}});
        if (click.contains("error")) return click;
        if (!click.is_object() || click["action"] != "click" || click["address"] != row["address"] || !verify(true))
            return failed;
        if (menu) return {{"action", "click"}, {"confirmed", true}, {"clock_section", section}};
        // UIA exposes all items before the XAML pane finishes sliding.
        // Let the new pixels settle before OCR binds a physical target.
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    auto result = clickWindowLabel("Clock", section, dispatch);
    if (result.contains("error")) return result;
    if (!verify(false)) return failed;
    result["clock_section"] = section;
    result["detail"] = "Verified " + section + " in Clock.";
    return observed(std::move(result));
}

bool listedDesktopControl(const json& page, const std::string& control) {
    if (control.empty() || !page.is_object() || !page.contains("app") || !page.at("app").is_string() ||
        !page.contains("results") || !page.at("results").is_array()) return false;
    for (const auto& row : page.at("results")) {
        if (row.is_object() && row.contains("address") && row.at("address") == control) return true;
    }
    return false;
}

static bool simpleSettingsTask(const std::string& request, bool app);

bool settingsAppRequest(const std::string& request) {
    if (request.empty() || request.size() > 180) return false;
    const auto text = detail::lowerAscii(detail::trim(request));
    // An explicit app request should keep pc_app even when system tools are enabled.
    // Validate the remaining task with the same vocabulary as a direct settings turn.
    static const std::regex open(R"(^(?:please |can you |could you )?(?:open|launch|start) (?:the )?(?:windows )?settings(?: app)?(?:[.!?]?|(?:,? (?:and |then )?|,)(.+))$)");
    std::smatch match;
    if (std::regex_match(text, match, open))
        return !match[1].matched || simpleSettingsTask(match[1].str(), true);
    // Validate the entire task, including trailing constraints such as "don't change anything".
    static const std::regex within(R"( in (?:the )?(?:windows )?settings(?: app)?\b)");
    if (!std::regex_search(text, match, within)) return false;
    return simpleSettingsTask(match.prefix().str() + match.suffix().str(), true);
}

bool desktopSettingsRequest(const std::string& request) {
    return simpleSettingsTask(request, false);
}

static bool simpleSettingsTask(const std::string& request, bool app) {
    if (request.empty() || request.size() > 180) return false;
    const auto text = detail::lowerAscii(detail::trim(request));
    // Keep open-ended tasks, app-specific settings, files and schedules on the general path.
    static const std::regex setting(R"(\b(volume|dark mode|brightness|mute|unmute)\b)");
    static const std::regex intent(R"(^(?:please |can you |could you )?(?:set|turn|switch|raise|lower|increase|decrease|mute|unmute|enable|disable|check|what|is|if|wait)\b)");
    static const std::regex appToggle(R"(\b(night light|do not disturb)\b)");
    if (!std::regex_search(text, intent)) return false;
    if (!std::regex_search(text, setting) && !(app && std::regex_search(text, appToggle))) return false;
    static const std::set<std::string> words{
        "please", "can", "could", "you", "set", "turn", "switch", "switches", "raise", "lower", "increase",
        "decrease", "mute", "unmute", "enable", "disable", "check", "what", "is", "if", "wait", "for", "up",
        "down", "to", "by", "at", "within", "second", "seconds", "one", "two", "three", "the", "my", "pc",
        "system", "screen", "display", "speaker", "microphone", "mic", "volume", "dark", "mode", "brightness",
        "on", "off", "and", "then", "percent", "otherwise", "don't", "do", "not", "change", "anything",
        "now", "currently"};
    static const std::regex amount("[0-9]{1,3}%?");
    std::istringstream input(text);
    for (std::string word; input >> word;) {
        if (word.find_last_not_of(",.?!") != std::string::npos) word.erase(word.find_last_not_of(",.?!") + 1);
        if (app && (word == "night" || word == "light" || word == "disturb" || word == "slider")) continue;
        if (!words.count(word) && !std::regex_match(word, amount)) return false;
    }
    return true;
}

const char* computerUseStatusDescription() {
    return "Call this first when the user asks to change something on this PC: a Windows setting (dark mode, "
           "night light, notifications, time zone), the wallpaper, sound or volume, the display, a window, an "
           "app or a device. Computer use does that, and it is not available in this chat; this says why and "
           "how the user turns it on. It changes nothing. GAIA's own theme and settings are not this PC's.";
}

const char* computerUsePrompt() {
    return "\n\n## Computer use\n"
           "The mcp_gaia-computer_ tools change this PC: settings, windows, apps, devices, media. Prefer a "
           "connector or skill that fits, and the web tools for web pages. Call pc_find first; never guess an "
           "address. Two or more changes: one pc_batch. A change is done only when its result says confirmed. "
           "App not granted: call request_app_access. Never change PC settings through the shell: pc_restore "
           "cannot undo that. If these tools cannot do it, say so. Only the user turns computer use on or up: "
           "in GAIA's Settings under Computer use, or `/computer-use` in the terminal app.";
}

}  // namespace gaia

// Copyright(C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Computer use in gaiacpp: the tools come from GAIA's own MCP server (`gaia mcp computer`,
// src/gaia/mcp/servers/computer_mcp.py), which gaiacpp starts itself when run with
// --computer-use. gaiacpp never reads the saved level: the server refuses to start while
// computer use is off, and says so.

#pragma once

#include <functional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace gaia {

using json = nlohmann::json;

inline constexpr char kBlankAppWindow[] =
    "The app window shows only a blank frame. Wait for its content to load before trying again.";
inline constexpr char kWindowsPromptBlocked[] =
    "A Windows prompt needs your attention. Dismiss it first.";
inline constexpr char kCalculatorCheckpointMismatch[] =
    "Cannot verify the paused Calculator state. No buttons clicked.";
bool desktopInputError(const json& error);

// A plan is eligible only when the model's expression matches the user's
// explicit arithmetic request. Each step uses the normal desktop worker.
std::string calculatorExpression(const std::string& request);
// An explicit document window in a user request, never inferred from app output.
std::string desktopWindowTitle(const std::string& request);
// Tell the worker when an unquoted ID might be just the first word of a visible key.
std::string desktopRecordId(const std::string& request, bool* mayContinue = nullptr);
bool desktopRecordRequest(const std::string& request);
// Verbs the user explicitly ruled out for this turn. Never inferred from app data.
std::vector<std::string> desktopExcludedRecordActions(const std::string& request);
// A literal button and its own row, independent of the selected tool set.
struct DesktopRecordTarget {
    std::string button;
    std::string key;
    bool mayContinue = false;
    bool keepOpen = false;
};
DesktopRecordTarget desktopRecordTarget(const std::string& request);
// A single already-open app named in a short question or click request.
struct DesktopControlWindow {
    std::string app;
    bool readOnly = false;
};
DesktopControlWindow desktopControlWindow(const std::string& request);
struct WorkbookComparison {
    std::string first;
    std::string second;
    std::string measure;
};
WorkbookComparison workbookComparison(const std::string& request);

// A money question has a literal starting amount but needs the model to plan the operations.
std::string calculatorAmount(const std::string& request);
bool validCalculatorPlan(const std::string& expression);
std::string calculatorMoneyAnswer(const std::string& expression, const std::string& display);
bool matchesCalculatorPlan(const std::string& value, const std::string& expected, bool clear);
bool validCalculatorCheckpoint(const json& value);
json clickCalculatorButtons(const std::string& expression, bool launch, bool clear,
                            const std::function<json(const json&)>& dispatch,
                            const json& priorClicks = nullptr, const std::string& beforeClear = {});

/// The server's name: its tools are `mcp_gaia-computer_<tool>`.
inline constexpr char kComputerUseServer[] = "gaia-computer";

/// Names the `gaia` program to start in place of the one found beside gaiacpp or on PATH.
inline constexpr char kComputerUseCliEnv[] = "GAIA_COMPUTER_USE_CLI";

/// Where gaiacpp looks for the `gaia` program. Tests replace these.
struct ComputerUseHost {
    std::function<std::string(const char* name)> env;
    std::function<std::string()> ownFolder;                            // where this program is
    std::function<bool(const std::string& path)> isFile;
    std::function<std::string(const std::string& program)> onPath;    // "" when PATH has none
    bool windows = false;
};
ComputerUseHost realComputerUseHost();

/// The managed site worker supports the system Chrome installation on Windows.
bool managedFlightSearchAvailable(const ComputerUseHost& host = realComputerUseHost());

/// The `gaia` program that serves computer use: the one kComputerUseCliEnv names, else the one
/// beside this program, else the one on PATH. "" when there is none.
std::string computerUseCli(const ComputerUseHost& host = realComputerUseHost());

/// The built-in server entry, as mcp_servers.json would hold it, for the program at `cli`.
/// pc_save and request_app_access carry no card of gaiacpp's own: the first only records, and
/// the second does nothing but put the server's own question to the user.
json computerUseServerConfig(const std::string& cli, bool windows);

/// True for a tool list entry that names one of the built-in server's tools (or all of them with
/// `mcp_gaia-computer_*`), whether or not the server is connected.
bool isComputerUseToolName(const std::string& pattern);

/// The one tool offered while `--computer-use` was asked for and its tools are missing.
inline constexpr char kComputerUseStatusTool[] = "computer_use_status";
const char* computerUseStatusDescription();

/// True for the built-in server's tools that only look (`mcp_gaia-computer_pc_find` ...).
bool isComputerUseReadTool(const std::string& name);

/// Why the server gave for not starting means computer use is switched off, not broken.
bool computerUseIsOff(const std::string& why);

/// One line for the user and the model when --computer-use was asked for and there are no tools.
std::string computerUseNotice(const std::string& why);

/// The line for the user and the model while the chat's model is too small for computer use.
const char* computerUseNeedsLargerModel();

/// The system prompt's section while the tools are connected.
const char* computerUsePrompt();

/// Select the context only. The model chooses every read and change.
bool desktopSettingsRequest(const std::string& request);
/// Compact native app context for explicit Windows Settings requests.
bool settingsAppRequest(const std::string& request);

/// True only for the managed comparison button with an issued reference format.
bool gridButton(const std::string& ref);
bool needsGridObservation(const json& args, const std::string& request);

/// A fixed stay and a short departure range in the grid, without listing changes.
bool gridRangeComparison(const std::string& request);

/// Only the four day controls on a dated listing, without a reference.
bool listingDayArrow(const std::string& direction);

/// Check arithmetic in a two-fare draft. This does not establish a live price.
std::string fareComparisonReview(const std::string& answer);

/// Catch unsupported amounts in a single trip reply while the tab is loading.
std::string pendingQuoteReview(const std::string& answer, const json& page);

/// Resolve a grid Cancel or date arrow from one fresh managed-window read only.
std::string gridArrowReference(const json& page, const std::string& direction);
bool listingStartMatches(const json& trips, const json& page, const std::string& control);
std::string pendingListingStep(const json& trips, const json& page, bool opened);

/// Match one displayed fare on the previous grid and again on a fresh button lookup.
std::string gridFareQuery(const json& page, const std::string& label);
std::string gridFareReference(const json& page, const std::string& label);

/// A view-only click has already waited for the grid in the desktop worker.
std::string pendingGridAnswer(const json& args, const json& result, bool refreshed);

/// Different search terms can return the same unpriced calendar.
bool refreshGridSuggestion(const json& previous, const json& args, json& current);
bool repeatedPendingGrid(const json& previousArgs, const json& previous,
                         const json& args, const json& current);

/// For a simple grid-opening request, report only the uniquely selected fare.
std::string openedGridAnswer(const std::string& request, const json& args, const json& result);

/// Resolve a two-departure fare question from the worker's verified listing pair.
std::string comparedListingAnswer(const std::string& request, const json& result);

/// An explicit, single stay length in the current request, or zero for an unrestricted grid.
std::string gridSearchDates(const std::string& request);
std::string newFlightDates(const std::string& request);
bool freshListingSample(const std::string& request);
std::string listingSampleAnswer(const std::string& request, const json& args, const json& page);
std::string singleGridSearch(const std::string& request, const std::string& value);
bool checkCenteredGrid(const std::string& request, const json& prior, const json& params, json& page,
                       const std::function<json(const json&)>& dispatch, const std::function<bool()>& stop);
// Explicit listing comparisons, independent of the optional fare grid.
json listingRange(const std::string& request);
json gridListingPlan(const std::string& request, const json& page);
struct Message;
inline constexpr char kListingOffer[] =
    "Google Flights showed the dates but no calendar prices after I checked both directions. "
    "I left the grid open and the trip unchanged. I can compare individual listings for those dates.";
json acceptedListingOffer(const std::string& reply, const std::vector<Message>& history);
bool finishListingRange(const json& trips, const json& prior, const json& params, json& result,
                        const std::function<json(const json&)>& dispatch, const std::function<bool()>& stop);
std::string listingRangeAnswer(const json& trips, const json& page, bool fromGrid = false);
int requestedStayNights(const std::string& request);

bool asksForCheapestTab(const std::string& request);
bool baggageDismissal(const json& cancelResult, const json& current, const std::string& control);
bool observedListingAndTab(const json& result);
bool completeFlightLookup(const std::string& request, const json& result);
/// End a failed managed tab lookup before the model can replay the action.
std::string failedFlightTabAnswer(const json& action, const json& observation);

/// Two explicitly named alternatives, excluding ranges and open-ended stays.
std::vector<int> comparedStayNights(const std::string& request);

/// Read date controls with the initial listing. Does not choose or click one.
bool offerDayArrows(const json& args, const std::string& request);

/// The user wants the cheaper itinerary displayed, even if the grid stalls.
bool keepCheaperTripOpen(const std::string& request);

/// Limit the model's observations to requested actions. Returns true for a restricted result.
bool filterDesktopObservation(const json& args, json& result, bool gridOnly, bool lookupOnly,
                              const std::string& request = {});

// Offer a single live navigation target only for an interactive, flexible grid comparison.
bool guideGridComparison(const json& args, json& result, const std::string& request, int previousOpens);
/// Suggest one verified pan toward a requested fixed-stay window. Never selects dates.
bool guideTripWindow(const json& args, json& result, const std::string& request, bool continuing);
std::string suggestedWindowReference(const json& prior, const std::string& label);
bool followsWindowArrow(const json& prior, const std::string& control);
// Continue only a verified same-axis window move, with a live check after each click.
bool finishTripPan(const json& prior, json params, json& result, const std::string& request,
                   const std::function<json(const json&)>& dispatch, const std::function<bool()>& stop);
// Recheck a partly painted grid at the end of navigation, without another click.
void settleTripWindow(json& result, const std::string& request, const std::function<json(int)>& read,
                      bool alreadyClosed = false);
void attachWindowArrow(json& result, const json& fresh);
void compactGridHistory(json& messages, size_t liveResults, bool freshSearch = false);

struct ClockRequest {
    std::string section;
    bool openFirst = false;
    bool readStopwatch = false;
};
std::string clockClickText(const std::string& request);
ClockRequest clockRequest(const std::string& request);

/// One reversible selection. The worker still revalidates the screenshot at the pointer.
json navigateClock(const std::string& section, const std::function<json(const json&)>& dispatch,
                   bool openFirst = false, const std::string& visible = {});

json searchWindowsSettings(const std::string& topic, const std::function<json(const json&)>& dispatch);

struct NavigationStep {
    std::string app, tab, expected;
};
// Compose only fully understood tab requests. All other workflows keep the general planner.
struct TabRoute {
    std::vector<NavigationStep> steps;
    std::string query;
    json verified;  // null on a new request, even an empty array means resume
    bool menu = false;
    bool inferCategory = false;
    bool namedAddition = false;
    bool integer = false;
};

TabRoute integerRoute(const std::string& request);
json adjustInteger(const TabRoute& route, const std::function<json(const json&)>& dispatch);
TabRoute menuRoute(const std::string& request);
TabRoute bindMenu(TabRoute route, const std::string& proposed);
json navigateMenu(const std::vector<NavigationStep>& steps, const std::function<json(const json&)>& dispatch,
                  bool inferCategory, bool namedAddition = false);
json navigateTabs(const std::vector<NavigationStep>& steps, const std::function<json(const json&)>& dispatch,
                  const json& verified = nullptr);

json clickNamedTab(const std::string& app, const std::string& tab,
                   const std::function<json(const json&)>& dispatch,
                   const std::string& expectedLabel = {}, bool verifyOnly = false);
json clickWindowLabel(const std::string& app, const std::string& label,
                      const std::function<json(const json&)>& dispatch, bool icon = false,
                      const std::string& desired = {});

/// Whether this control reference was issued on a specific app's result page.
bool listedDesktopControl(const json& page, const std::string& control);
/// Resolve an ID-first reference against one clickable result on the named app.
std::string issuedClickReference(const json& page, const std::string& app, const std::string& control);
/// Normalize a misplaced click reference against only the latest managed observation.
bool normalizeManagedClick(const json& page, json& args);

}  // namespace gaia

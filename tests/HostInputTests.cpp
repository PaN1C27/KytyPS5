// Exercise production host input with deterministic gamepads and guest output.
#include <SDL3/SDL.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <string>
#include <vector>

namespace {
void Check(bool condition, const char* message) {
	if (!condition) {
		std::fprintf(stderr, "HostInputTests: %s\n", message);
		std::abort();
	}
}

std::array<Sint16, 2> physical_stick {};
std::array<int, 2>    guest_stick {128, 128};
uint32_t              guest_buttons = 0;
bool                  guest_touch   = false;
Uint64                now           = 1000;
Sint32                wait_timeout  = 0;

SDL_Window*           fake_focused_window      = nullptr;
SDL_WindowID          fake_window_id           = 7;
bool                  fake_relative_mode       = false;
int                   fake_relative_mode_calls = 0;
int                   fake_relative_state_calls = 0;
float                 fake_rel_x               = 0.0f;
float                 fake_rel_y               = 0.0f;
std::deque<SDL_Event> fake_event_queue;

struct ScopedEnv {
	std::string name;
	std::string old_value;
	bool        had_old = false;

	ScopedEnv(const char* key, const char* value): name(key) {
		if (const char* prev = std::getenv(key); prev != nullptr) {
			had_old   = true;
			old_value = prev;
		}
		Set(value);
	}
	~ScopedEnv() {
		if (had_old) {
			Set(old_value.c_str());
		} else {
			Set(nullptr);
		}
	}

private:
	void Set(const char* value) const {
#if defined(_WIN32)
		_putenv_s(name.c_str(), value != nullptr ? value : "");
#else
		if (value != nullptr) {
			setenv(name.c_str(), value, 1);
		} else {
			unsetenv(name.c_str());
		}
#endif
	}
};

struct Touch {
	bool  down;
	float x;
	float y;
	bool  click;
};
// Finger 1 of the host input controller.
std::vector<Touch> host_touches;
} // namespace

namespace Fake {
SDL_Gamepad* GetGamepadFromID(SDL_JoystickID id) {
	return id == 1 || id == 2 ? reinterpret_cast<SDL_Gamepad*>(static_cast<uintptr_t>(id))
	                          : nullptr;
}
Sint16 GetGamepadAxis(SDL_Gamepad*, SDL_GamepadAxis axis) {
	return physical_stick[axis == SDL_GAMEPAD_AXIS_LEFTY ? 1 : 0];
}
Uint64 GetTicks() {
	return now;
}
bool WaitEventTimeout(SDL_Event* out, Sint32 timeout) {
	wait_timeout = timeout;
	if (!fake_event_queue.empty()) {
		if (out != nullptr) {
			*out = fake_event_queue.front();
		}
		fake_event_queue.pop_front();
		return true;
	}
	return false;
}
bool HideCursor() {
	return true;
}
bool ShowCursor() {
	return true;
}
SDL_MouseButtonFlags GetMouseState(float* x, float* y) {
	*x = *y = 0.0f;
	return 0;
}
SDL_Window* GetKeyboardFocus() {
	return fake_focused_window;
}
SDL_WindowID GetWindowID(SDL_Window* window) {
	return window != nullptr ? fake_window_id : 0;
}
bool SetWindowRelativeMouseMode(SDL_Window*, bool enabled) {
	fake_relative_mode = enabled;
	++fake_relative_mode_calls;
	return true;
}
SDL_MouseButtonFlags GetRelativeMouseState(float* x, float* y) {
	++fake_relative_state_calls;
	if (x != nullptr) {
		*x = fake_rel_x;
	}
	if (y != nullptr) {
		*y = fake_rel_y;
	}
	fake_rel_x = 0.0f;
	fake_rel_y = 0.0f;
	return 0;
}
int PeepEvents(SDL_Event* events, int numevents, SDL_EventAction action, Uint32 minType,
               Uint32 maxType) {
	if (action != SDL_GETEVENT || events == nullptr || numevents <= 0) {
		return 0;
	}
	int copied = 0;
	for (auto it = fake_event_queue.begin(); it != fake_event_queue.end() && copied < numevents;) {
		if (it->type >= minType && it->type <= maxType) {
			events[copied++] = *it;
			it               = fake_event_queue.erase(it);
		} else {
			++it;
		}
	}
	return copied;
}
bool PushEvent(SDL_Event* event) {
	if (event != nullptr) {
		fake_event_queue.push_back(*event);
	}
	return true;
}
} // namespace Fake

#define SDL_GetGamepadFromID           Fake::GetGamepadFromID
#define SDL_GetGamepadAxis             Fake::GetGamepadAxis
#define SDL_GetTicks                   Fake::GetTicks
#define SDL_WaitEventTimeout           Fake::WaitEventTimeout
#define SDL_HideCursor                 Fake::HideCursor
#define SDL_ShowCursor                 Fake::ShowCursor
#define SDL_GetMouseState              Fake::GetMouseState
#define SDL_GetKeyboardFocus           Fake::GetKeyboardFocus
#define SDL_GetWindowID                Fake::GetWindowID
#define SDL_SetWindowRelativeMouseMode Fake::SetWindowRelativeMouseMode
#define SDL_GetRelativeMouseState      Fake::GetRelativeMouseState
#define SDL_PeepEvents                 Fake::PeepEvents
#define SDL_PushEvent                  Fake::PushEvent
#include "graphics/presentation/window/hostInput.cpp"
#undef SDL_GetGamepadFromID
#undef SDL_GetGamepadAxis
#undef SDL_GetTicks
#undef SDL_WaitEventTimeout
#undef SDL_HideCursor
#undef SDL_ShowCursor
#undef SDL_GetMouseState
#undef SDL_GetKeyboardFocus
#undef SDL_GetWindowID
#undef SDL_SetWindowRelativeMouseMode
#undef SDL_GetRelativeMouseState
#undef SDL_PeepEvents
#undef SDL_PushEvent

namespace Libs::Controller {
void SetButton(int id, uint32_t button, bool down) {
	if (id == 1) {
		guest_buttons = down ? guest_buttons | button : guest_buttons & ~button;
	}
}
void SetAxis(int id, Axis axis, int value) {
	if (id == 1 && (axis == Axis::LeftX || axis == Axis::LeftY)) {
		guest_stick[axis == Axis::LeftY ? 1 : 0] = value;
	}
}
void SetTouchPad(int id, int finger, bool down, float x, float y, bool click) {
	if (id == 1 && finger == 1) {
		guest_touch = down;
	}
	if (id == HOST_INPUT_CONTROLLER_ID && finger == 1) {
		host_touches.push_back({down, x, y, click});
	}
}
void SetRightStick(int, int, int) {}
void ResetInputState() {
	guest_buttons = 0;
	guest_stick   = {128, 128};
	guest_touch   = false;
}
void ToggleGyroEmulation(int) {}
void CycleSetting(Setting) {}
} // namespace Libs::Controller

namespace {
using namespace Libs::Graphics;
using namespace Libs::Controller;

struct Inputs {
	Inputs() {
		physical_stick = {};
		guest_stick    = {128, 128};
		guest_buttons  = 0;
		guest_touch    = false;
		HostInputInit(nullptr);
	}
	~Inputs() { HostInputShutdown(); }
};

void TestTouchPadStickHandoff() {
	Inputs inputs;
	physical_stick = {SDL_JOYSTICK_AXIS_MAX, SDL_JOYSTICK_AXIS_MIN};
	guest_stick    = {255, 0};
	HostInputToggleGamepadTouchPad(1);
	Check(guest_stick == std::array {128, 128}, "entering touchpad mode retained guest movement");
	PollGamepadTouchPad(1008);
	const auto cursor = GetHostInputTouchPadVisualState();
	Check(cursor.x > 0.5f && cursor.y < 0.5f,
	      "entering touchpad mode did not sample an already-held stick");
	Check(HostInputGamepadAxis(1, true, 127) && HostInputGamepadAxis(1, false, 127),
	      "touchpad mode did not capture stick releases");
	Check(guest_stick == std::array {128, 128}, "touchpad movement leaked to guest axes");
	// Sample current physical axes on exit even if an event was consumed elsewhere.
	physical_stick = {SDL_JOYSTICK_AXIS_MIN, SDL_JOYSTICK_AXIS_MAX};
	HostInputToggleGamepadTouchPad(1);
	Check(guest_stick == std::array {0, 255}, "leaving touchpad mode did not restore current axes");
	Check(!HostInputGamepadAxis(1, true, 127), "leaving touchpad mode retained stick capture");
}

void TestKeyboardSwitchesFromGamepadTouchPad() {
	Inputs inputs;
	physical_stick = {SDL_JOYSTICK_AXIS_MIN, SDL_JOYSTICK_AXIS_MAX};
	HostInputToggleGamepadTouchPad(1);
	Check(HostInputGamepadDrawButton(1, true) && guest_touch, "gamepad drawing did not start");
	HostInputKey(SDLK_F6, true);
	Check(GetHostInputTouchPadVisualState().enabled && !HostInputGamepadAxis(1, true, 127),
	      "F6 failed to switch from gamepad to mouse touchpad mode");
	Check(!guest_touch && guest_stick == std::array {0, 255},
	      "switching to mouse touchpad mode retained gamepad input capture");
	HostInputKey(SDLK_F6, false);
	HostInputKey(SDLK_F6, true);
	Check(!GetHostInputTouchPadVisualState().enabled, "F6 failed to disable mouse touchpad mode");
}

void TestIndependentTriggerEdges() {
	Inputs inputs;
	HostInputPadTrigger(2, true, 255);
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "an inactive pad suppressed the active trigger press");
	HostInputPadTrigger(2, true, 0);
	HostInputPadTrigger(1, true, 0);
	Check(guest_buttons == 0, "an inactive pad suppressed the active trigger release");
	HostInputPadTrigger(1, false, 255);
	HostInputPadTrigger(1, true, 255);
	HostInputPadTrigger(1, true, 0);
	Check(guest_buttons == PAD_BUTTON_CIRCLE, "left and right trigger edges were mixed");
	HostInputPadTrigger(1, false, 0);
	Check(guest_buttons == 0, "right trigger release was lost");
}

void TestTriggerLifecycleReset() {
	Inputs inputs;
	HostInputPadTrigger(1, true, 255);
	HostInputDisconnectGamepad(1);
	guest_buttons = 0;
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "disconnect retained a previous trigger press");
	HostInputShutdown();
	guest_buttons = 0;
	HostInputInit(nullptr);
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "shutdown retained a previous trigger press");
}

void TestRemapReleasesHeldInput() {
	Inputs inputs;
	physical_stick = {SDL_JOYSTICK_AXIS_MIN, SDL_JOYSTICK_AXIS_MAX};
	HostInputPadTrigger(1, true, 255);
	HostInputToggleGamepadTouchPad(1);
	Check(HostInputGamepadDrawButton(1, true) && guest_touch, "gamepad drawing did not start");
	HostInputRemapGamepad(1);
	Check(guest_buttons == 0 && !guest_touch && guest_stick == std::array {0, 255} &&
	          !HostInputGamepadAxis(1, true, 127),
	      "remap did not release held input or restore the current stick");
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "remap retained a previous trigger press");
}

// Runs one window loop iteration at time_ms and returns its event wait.
Sint32 WaitAt(Uint64 time_ms) {
	now = time_ms;
	SDL_Event event {};
	(void)HostInputWaitEvent(&event, 1000);
	return wait_timeout;
}

bool Near(float a, float b) {
	return std::abs(a - b) < 0.001f;
}

void TestTouchPadSwipes() {
	Inputs               inputs;
	constexpr float      diag = 0.3f * DIAGONAL_SWIPE;
	constexpr std::array keys = {SDLK_U, SDLK_N, SDLK_B, SDLK_M, SDLK_Y, SDLK_O, SDLK_V, SDLK_P};
	constexpr std::array dx   = {0.0f, 0.0f, -0.3f, 0.3f, -diag, diag, -diag, diag};
	constexpr std::array dy   = {-0.3f, 0.3f, 0.0f, 0.0f, -diag, -diag, diag, diag};
	for (std::size_t i = 0; i < keys.size(); i++) {
		host_touches.clear();
		now = 1000;
		HostInputKey(keys[i], true);
		HostInputKey(keys[i], false);
		Check(WaitAt(1000) == 8 && WaitAt(1200) == 8 && WaitAt(1201) == 1000,
		      "a swipe did not poll every 8 ms for 200 ms");
		const auto& t = host_touches;
		Check(t.size() == 3 && t[0].down && t[1].down && !t[2].down && !t[0].click && !t[1].click &&
		          !t[2].click,
		      "a swipe clicked or did not lift its finger after 200 ms");
		Check(Near(t[0].x, 0.5f - dx[i]) && Near(t[0].y, 0.5f - dy[i]) &&
		          Near(t[1].x, 0.5f + dx[i]) && Near(t[1].y, 0.5f + dy[i]),
		      "a swipe moved the wrong way");
	}
	host_touches.clear();
	now = 1000;
	HostInputKey(SDLK_U, true);
	WaitAt(1100);
	HostInputKey(SDLK_M, true);
	WaitAt(1100);
	Check(host_touches.size() == 3 && !host_touches[1].down && !host_touches[1].click &&
	          host_touches[2].down && Near(host_touches[2].x, 0.2f),
	      "a new swipe did not lift the unfinished one first");
}

void TestMouseTouchPadDrawingDoesNotClick() {
	Inputs inputs;
	host_touches.clear();
	HostInputKey(SDLK_F6, true);
	HostInputKey(SDLK_F6, false);
	Check(GetHostInputTouchPadVisualState().enabled,
	      "F6 did not enable mouse touchpad mode");
	HostInputMouseTouchPad(true, 100.0f, 100.0f);
	HostInputMouseMotion(200.0f, 150.0f);
	HostInputMouseTouchPad(false, 200.0f, 150.0f);
	Check(host_touches.size() == 3u && host_touches[0].down && host_touches[1].down &&
	          !host_touches[2].down && !host_touches[0].click && !host_touches[1].click &&
	          !host_touches[2].click,
	      "mouse touchpad drawing clicked the touchpad button or missed touch transitions");
	HostInputKey(SDLK_F6, true);
	HostInputKey(SDLK_F6, false);
	Check(!GetHostInputTouchPadVisualState().enabled,
	      "F6 did not disable mouse touchpad mode");
}

void TestKeyboardTouchPadDrawingCurve() {
	Inputs inputs;
	host_touches.clear();
	now = 1000;
	HostInputKey(SDLK_F6, true);
	HostInputKey(SDLK_F6, false);
	Check(GetHostInputTouchPadVisualState().enabled,
	      "F6 did not enable touchpad mode for keyboard drawing");
	// Start drawing at center without clicking the touchpad button or sending Cross.
	HostInputKey(SDLK_J, true);
	Check(host_touches.size() == 1u && host_touches[0].down && !host_touches[0].click &&
	          Near(host_touches[0].x, 0.5f) && Near(host_touches[0].y, 0.5f),
	      "keyboard Cross in touchpad mode did not start touch at center");
	// Trace right, then curve down-right, then down without lifting the finger.
	HostInputKey(SDLK_D, true);
	Check(WaitAt(1000) == 8 && WaitAt(1050) == 8, "keyboard touchpad polling did not schedule 8 ms");
	const float x_after_right = host_touches.back().x;
	const float y_after_right = host_touches.back().y;
	Check(x_after_right > 0.5f && Near(y_after_right, 0.5f),
	      "keyboard LeftStickRight did not move touchpad cursor right");
	HostInputKey(SDLK_S, true);
	WaitAt(1100);
	const float x_after_diag = host_touches.back().x;
	const float y_after_diag = host_touches.back().y;
	Check(x_after_diag > x_after_right && y_after_diag > y_after_right,
	      "keyboard LeftStickRight+Down did not curve cursor down-right");
	HostInputKey(SDLK_D, false);
	WaitAt(1150);
	Check(Near(host_touches.back().x, x_after_diag) && host_touches.back().y > y_after_diag,
	      "keyboard LeftStickDown did not continue cursor downward");
	HostInputKey(SDLK_S, false);
	HostInputKey(SDLK_J, false);
	Check(!host_touches.back().down && !host_touches.back().click &&
	          Near(host_touches.back().x, x_after_diag) && host_touches.back().y > y_after_diag,
	      "releasing Cross did not lift finger at final curved position");
	Check(WaitAt(1160) == 1000, "releasing movement keys did not stop keyboard touchpad polling");
	HostInputKey(SDLK_F6, true);
	HostInputKey(SDLK_F6, false);
	Check(!GetHostInputTouchPadVisualState().enabled, "F6 did not disable touchpad mode");
}

void TestDisabledMappingTabs() {
	Config::ConfigOptions options;
	const auto south = InputMap::SourceFromButton(SDL_GAMEPAD_BUTTON_SOUTH);
	Config::Load(options);
	const InputMap defaults;
	Check(!defaults.Custom() && defaults.PadControl(south) == ControlFromName("Cross"),
	      "empty configuration lost its default mappings");
	options.keymap = {"Keyboard=Disabled"};
	Config::Load(options);
	const InputMap keyboard_disabled;
	Check(keyboard_disabled.Custom() && keyboard_disabled.FindKey(SDLK_J) == INVALID_CONTROL &&
	          keyboard_disabled.PadControl(south) == ControlFromName("Cross"),
	      "disabling keyboard mappings changed gamepad defaults or restored keyboard input");
	for (const auto& keymap: {Config::Keymap {"Pad=Disabled"},
	                          Config::Keymap {"Keyboard=Disabled", "Pad=Disabled"}}) {
		options.keymap = keymap;
		Config::Load(options);
		const InputMap disabled;
		Check(disabled.Custom() == (keymap.size() == 2),
		      "disabling gamepad mappings changed keyboard defaults");
		for (std::size_t source = 0; source < PAD_SOURCES.size(); source++) {
			Check(disabled.PadControl(source) == INVALID_CONTROL,
			      "a disabled gamepad mapping reverted to its default");
		}
	}
	options.keymap = {"Cross=J", "Pad:Circle=South"};
	Config::Load(options);
	const InputMap mapped;
	Check(mapped.Custom() && mapped.FindKey(SDLK_J) == ControlFromName("Cross") &&
	          mapped.PadControl(south) == ControlFromName("Circle"),
	      "explicit mappings no longer override defaults");
}

void TestFocusRecoveryAndRawMouseBatching() {
	auto* fake_window          = reinterpret_cast<SDL_Window*>(static_cast<uintptr_t>(0x1000));
	fake_focused_window        = fake_window;
	fake_window_id             = 42;
	fake_relative_mode         = false;
	fake_relative_mode_calls   = 0;
	fake_relative_state_calls  = 0;
	fake_rel_x                 = 0.0f;
	fake_rel_y                 = 0.0f;
	fake_event_queue.clear();
	now = 2000;

	HostInputInit(fake_window);
	HostInputToggleMouseToJoystick();
	Check(g_mouse.enabled && fake_relative_mode && fake_relative_mode_calls == 1,
	      "mouse-to-joystick did not enable relative mouse mode");

	// Simulate Alt-Tab focus loss followed by focus regain.
	SDL_Event lost {};
	lost.type            = SDL_EVENT_WINDOW_FOCUS_LOST;
	lost.window.windowID = fake_window_id;
	fake_event_queue.push_back(lost);
	SDL_Event out {};
	Check(HostInputWaitEvent(&out, 1000) && out.type == SDL_EVENT_WINDOW_FOCUS_LOST,
	      "did not dequeue focus lost event");
	Check(g_mouse.next_poll == 0, "focus lost did not clear mouse next_poll");

	fake_relative_mode = false;
	fake_rel_x         = 99.0f;
	fake_rel_y         = -55.0f;
	const int prev_rel_calls   = fake_relative_mode_calls;
	const int prev_state_calls = fake_relative_state_calls;
	now                        = 2500;
	SDL_Event gained {};
	gained.type            = SDL_EVENT_WINDOW_FOCUS_GAINED;
	gained.window.windowID = fake_window_id;
	fake_event_queue.push_back(gained);
	Check(HostInputWaitEvent(&out, 1000) && out.type == SDL_EVENT_WINDOW_FOCUS_GAINED,
	      "did not dequeue focus gained event");
	Check(fake_relative_mode && fake_relative_mode_calls == prev_rel_calls + 1,
	      "focus regain did not re-assert relative mouse mode");
	Check(fake_relative_state_calls > prev_state_calls && fake_rel_x == 0.0f && fake_rel_y == 0.0f,
	      "focus regain did not flush stale relative mouse delta");
	Check(g_mouse.next_poll == now + MOUSE_POLL_INTERVAL_MS,
	      "focus regain did not re-arm mouse poll timer");

	// Raw mouse batching is OFF by default.
	{
		ScopedEnv off_env("KYTY_MOUSE_RAW_BATCH", nullptr);
		fake_event_queue.clear();
		SDL_Event m1 {};
		m1.type            = SDL_EVENT_MOUSE_MOTION;
		m1.motion.windowID = fake_window_id;
		m1.motion.which    = 1;
		m1.motion.xrel     = 3.0f;
		m1.motion.yrel     = -2.0f;
		SDL_Event m2       = m1;
		m2.motion.xrel     = 4.0f;
		m2.motion.yrel     = 5.0f;
		fake_event_queue.push_back(m1);
		fake_event_queue.push_back(m2);
		Check(HostInputWaitEvent(&out, 1000) && Near(out.motion.xrel, 3.0f) &&
		          Near(out.motion.yrel, -2.0f) && fake_event_queue.size() == 1u,
		      "raw mouse batching ran even when KYTY_MOUSE_RAW_BATCH was unset");
	}

	// With KYTY_MOUSE_RAW_BATCH=1, queued motion events for the same window/device coalesce,
	// while events from another device are preserved in the queue.
	{
		ScopedEnv on_env("KYTY_MOUSE_RAW_BATCH", "1");
		fake_event_queue.clear();
		SDL_Event m1 {};
		m1.type             = SDL_EVENT_MOUSE_MOTION;
		m1.motion.windowID  = fake_window_id;
		m1.motion.which     = 1;
		m1.motion.x         = 10.0f;
		m1.motion.y         = 20.0f;
		m1.motion.xrel      = 3.0f;
		m1.motion.yrel      = -2.0f;
		m1.motion.timestamp = 100;
		SDL_Event m2        = m1;
		m2.motion.x         = 14.0f;
		m2.motion.y         = 25.0f;
		m2.motion.xrel      = 4.0f;
		m2.motion.yrel      = 5.0f;
		m2.motion.timestamp = 105;
		SDL_Event other_dev = m1;
		other_dev.motion.which = 2;
		other_dev.motion.xrel  = 11.0f;
		fake_event_queue.push_back(m1);
		fake_event_queue.push_back(m2);
		fake_event_queue.push_back(other_dev);
		Check(HostInputWaitEvent(&out, 1000) && Near(out.motion.xrel, 7.0f) &&
		          Near(out.motion.yrel, 3.0f) && Near(out.motion.x, 14.0f) &&
		          Near(out.motion.y, 25.0f) && out.motion.timestamp == 105 &&
		          fake_event_queue.size() == 1u && fake_event_queue.front().motion.which == 2,
		      "KYTY_MOUSE_RAW_BATCH=1 did not coalesce matching motion deltas cleanly");
	}

	HostInputShutdown();
	fake_focused_window = nullptr;
	fake_event_queue.clear();
}
} // namespace

int main() {
	Config::Initialize();
	Config::ConfigOptions options;
	options.keymap = {"Pad:Cross=LeftTrigger",    "Pad:Circle=RightTrigger",
	                  "Cross=J",                  "LeftStickLeft=A",
	                  "LeftStickRight=D",         "LeftStickUp=W",
	                  "LeftStickDown=S",          "TouchPadMode=F6",
	                  "TouchPadSwipeUp=U",        "TouchPadSwipeDown=N",
	                  "TouchPadSwipeLeft=B",      "TouchPadSwipeRight=M",
	                  "TouchPadSwipeUpLeft=Y",    "TouchPadSwipeUpRight=O",
	                  "TouchPadSwipeDownLeft=V",  "TouchPadSwipeDownRight=P"};
	Config::Load(options);
	TestTouchPadStickHandoff();
	TestKeyboardSwitchesFromGamepadTouchPad();
	TestIndependentTriggerEdges();
	TestTriggerLifecycleReset();
	TestRemapReleasesHeldInput();
	TestTouchPadSwipes();
	TestMouseTouchPadDrawingDoesNotClick();
	TestKeyboardTouchPadDrawingCurve();
	TestFocusRecoveryAndRawMouseBatching();
	TestDisabledMappingTabs();
	Config::Shutdown();
	return 0;
}

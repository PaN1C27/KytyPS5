#include "graphics/host_gpu/renderer/nvprofile.h"

#include "common/common.h"
#include "common/logging/log.h"

#include <algorithm>
#include <cstring>
#include <mutex>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#endif

namespace Libs::Graphics::NvProfile {

namespace {

using NvdrsUnicodeString = uint16_t[UNICODE_STRING_MAX];

struct NvdrsProfileV1 {
	uint32_t           version;
	NvdrsUnicodeString profile_name;
	uint32_t           gpu_support;
	uint32_t           is_predefined;
	uint32_t           num_of_apps;
	uint32_t           num_of_settings;
};

struct NvdrsApplicationV1 {
	uint32_t           version;
	uint32_t           is_predefined;
	NvdrsUnicodeString app_name;
	NvdrsUnicodeString user_friendly_name;
	NvdrsUnicodeString launcher;
};

struct NvdrsBinarySetting {
	uint32_t value_length;
	uint8_t  value_data[4096];
};

union NvdrsSettingValue {
	uint32_t           dword_value;
	NvdrsBinarySetting binary_value;
	NvdrsUnicodeString string_value;
};

struct NvdrsSettingV1 {
	uint32_t           version;
	NvdrsUnicodeString setting_name;
	uint32_t           setting_id;
	uint32_t           setting_type;
	uint32_t           setting_location;
	uint32_t           is_current_predefined;
	uint32_t           is_predefined_valid;
	NvdrsSettingValue  predefined_value;
	NvdrsSettingValue  current_value;
};

static_assert(sizeof(NvdrsProfileV1) == 4116);
static_assert(sizeof(NvdrsApplicationV1) == 12296);
static_assert(sizeof(NvdrsSettingValue) == 4100);
static_assert(sizeof(NvdrsSettingV1) == 12320);

template <typename T>
constexpr uint32_t MakeVersion(uint32_t ver) noexcept {
	return static_cast<uint32_t>(sizeof(T)) | (ver << 16);
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

using NvStatus           = int32_t;
using NvDrsSessionHandle = void*;
using NvDrsProfileHandle = void*;

constexpr NvStatus NVAPI_OK                       = 0;
constexpr NvStatus NVAPI_ACCESS_DENIED            = -137;
constexpr uint32_t NVDRS_DWORD_TYPE               = 0;
constexpr uint32_t NVDRS_CURRENT_PROFILE_LOCATION = 0;

constexpr uint32_t ID_INITIALIZE                  = 0x0150E828u;
constexpr uint32_t ID_DRS_CREATE_SESSION          = 0x0694D52Eu;
constexpr uint32_t ID_DRS_DESTROY_SESSION         = 0xDAD9CFF8u;
constexpr uint32_t ID_DRS_LOAD_SETTINGS           = 0x375DBD6Bu;
constexpr uint32_t ID_DRS_SAVE_SETTINGS           = 0xFCBC7E14u;
constexpr uint32_t ID_DRS_CREATE_PROFILE          = 0xCC176068u;
constexpr uint32_t ID_DRS_FIND_PROFILE_BY_NAME    = 0x7E4A9A0Bu;
constexpr uint32_t ID_DRS_CREATE_APPLICATION      = 0x4347A9DEu;
constexpr uint32_t ID_DRS_FIND_APPLICATION_BY_NAME = 0xEEE566B2u;
constexpr uint32_t ID_DRS_SET_SETTING             = 0x577DD202u;
constexpr uint32_t ID_DRS_GET_SETTING             = 0x73BF8338u;

using PfnQueryInterface          = void*(__cdecl*)(uint32_t id);
using PfnInitialize              = NvStatus(__cdecl*)();
using PfnDrsCreateSession        = NvStatus(__cdecl*)(NvDrsSessionHandle*);
using PfnDrsDestroySession       = NvStatus(__cdecl*)(NvDrsSessionHandle);
using PfnDrsLoadSettings         = NvStatus(__cdecl*)(NvDrsSessionHandle);
using PfnDrsSaveSettings         = NvStatus(__cdecl*)(NvDrsSessionHandle);
using PfnDrsCreateProfile        = NvStatus(__cdecl*)(NvDrsSessionHandle, NvdrsProfileV1*,
                                                      NvDrsProfileHandle*);
using PfnDrsFindProfileByName    = NvStatus(__cdecl*)(NvDrsSessionHandle, uint16_t*,
                                                      NvDrsProfileHandle*);
using PfnDrsCreateApplication    = NvStatus(__cdecl*)(NvDrsSessionHandle, NvDrsProfileHandle,
                                                      NvdrsApplicationV1*);
using PfnDrsFindApplicationByName = NvStatus(__cdecl*)(NvDrsSessionHandle, uint16_t*,
                                                       NvDrsProfileHandle*, NvdrsApplicationV1*);
using PfnDrsSetSetting           = NvStatus(__cdecl*)(NvDrsSessionHandle, NvDrsProfileHandle,
                                                      NvdrsSettingV1*);
using PfnDrsGetSetting           = NvStatus(__cdecl*)(NvDrsSessionHandle, NvDrsProfileHandle,
                                                      uint32_t, NvdrsSettingV1*);

template <typename Fn>
bool Resolve(PfnQueryInterface query, uint32_t id, Fn& out) noexcept {
	out = reinterpret_cast<Fn>(query(id));
	return out != nullptr;
}

bool RunningUnderWine() noexcept {
	const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
	return ntdll != nullptr && GetProcAddress(ntdll, "wine_get_version") != nullptr;
}

bool GetExecutableBasenameUtf16(std::array<uint16_t, UNICODE_STRING_MAX>& out) noexcept {
	out.fill(0);
	wchar_t full_path[UNICODE_STRING_MAX] {};
	const DWORD len = GetModuleFileNameW(nullptr, full_path, static_cast<DWORD>(UNICODE_STRING_MAX));
	if (len == 0 || len >= UNICODE_STRING_MAX) {
		return false;
	}
	const wchar_t* name = full_path;
	for (DWORD i = 0; i < len; ++i) {
		if (full_path[i] == L'\\' || full_path[i] == L'/') {
			name = &full_path[i + 1];
		}
	}
	size_t idx = 0;
	while (name[idx] != L'\0' && idx + 1 < UNICODE_STRING_MAX) {
		wchar_t ch = name[idx];
		if (ch >= L'A' && ch <= L'Z') {
			ch = static_cast<wchar_t>(ch - L'A' + L'a');
		}
		out[idx] = static_cast<uint16_t>(ch);
		++idx;
	}
	return idx > 0;
}

void CopyUnicode(NvdrsUnicodeString& dst,
                 const std::array<uint16_t, UNICODE_STRING_MAX>& src) noexcept {
	std::memcpy(dst, src.data(), sizeof(dst));
}

void EnsureShaderHeapProfileImpl() {
	if (RunningUnderWine()) {
		LOGF("NvProfile: skipping NVIDIA DRS profile under Wine\n");
		return;
	}

	// Intentionally keep nvapi64.dll loaded for the process lifetime.
	const HMODULE nvapi = LoadLibraryW(L"nvapi64.dll");
	if (nvapi == nullptr) {
		return;
	}

	const auto query =
	    reinterpret_cast<PfnQueryInterface>(GetProcAddress(nvapi, "nvapi_QueryInterface"));
	if (query == nullptr) {
		LOGF("NvProfile: nvapi_QueryInterface not found\n");
		return;
	}

	PfnInitialize               fn_init        = nullptr;
	PfnDrsCreateSession         fn_create_sess = nullptr;
	PfnDrsDestroySession        fn_destroy_sess = nullptr;
	PfnDrsLoadSettings          fn_load        = nullptr;
	PfnDrsSaveSettings          fn_save        = nullptr;
	PfnDrsCreateProfile         fn_create_prof = nullptr;
	PfnDrsFindProfileByName     fn_find_prof   = nullptr;
	PfnDrsCreateApplication     fn_create_app  = nullptr;
	PfnDrsFindApplicationByName fn_find_app    = nullptr;
	PfnDrsSetSetting            fn_set_setting = nullptr;
	PfnDrsGetSetting            fn_get_setting = nullptr;

	if (!Resolve(query, ID_INITIALIZE, fn_init) ||
	    !Resolve(query, ID_DRS_CREATE_SESSION, fn_create_sess) ||
	    !Resolve(query, ID_DRS_DESTROY_SESSION, fn_destroy_sess) ||
	    !Resolve(query, ID_DRS_LOAD_SETTINGS, fn_load) ||
	    !Resolve(query, ID_DRS_SAVE_SETTINGS, fn_save) ||
	    !Resolve(query, ID_DRS_CREATE_PROFILE, fn_create_prof) ||
	    !Resolve(query, ID_DRS_FIND_PROFILE_BY_NAME, fn_find_prof) ||
	    !Resolve(query, ID_DRS_CREATE_APPLICATION, fn_create_app) ||
	    !Resolve(query, ID_DRS_FIND_APPLICATION_BY_NAME, fn_find_app) ||
	    !Resolve(query, ID_DRS_SET_SETTING, fn_set_setting) ||
	    !Resolve(query, ID_DRS_GET_SETTING, fn_get_setting)) {
		LOGF("NvProfile: failed to resolve required NVAPI DRS entry points\n");
		return;
	}

	if (const NvStatus st = fn_init(); st != NVAPI_OK) {
		LOGF("NvProfile: NvAPI_Initialize returned %d; skipping\n", st);
		return;
	}

	NvDrsSessionHandle session = nullptr;
	if (const NvStatus st = fn_create_sess(&session); st != NVAPI_OK || session == nullptr) {
		LOGF("NvProfile: NvAPI_DRS_CreateSession returned %d\n", st);
		return;
	}

	struct SessionGuard {
		PfnDrsDestroySession destroy;
		NvDrsSessionHandle   handle;
		~SessionGuard() {
			if (handle != nullptr && destroy != nullptr) {
				destroy(handle);
			}
		}
	} guard {fn_destroy_sess, session};

	if (const NvStatus st = fn_load(session); st != NVAPI_OK) {
		LOGF("NvProfile: NvAPI_DRS_LoadSettings returned %d\n", st);
		return;
	}

	std::array<uint16_t, UNICODE_STRING_MAX> app_name {};
	if (!GetExecutableBasenameUtf16(app_name)) {
		LOGF("NvProfile: could not query executable filename\n");
		return;
	}

	auto profile_name = EncodeUnicodeString("KytyPS5");

	NvDrsProfileHandle profile = nullptr;
	NvdrsApplicationV1 existing_app {};
	existing_app.version = MakeVersion<NvdrsApplicationV1>(1);
	bool profile_created = false;
	bool app_registered  = false;
	bool dirty           = false;

	if (fn_find_app(session, app_name.data(), &profile, &existing_app) == NVAPI_OK &&
	    profile != nullptr) {
		app_registered = true;
	} else {
		if (fn_find_prof(session, profile_name.data(), &profile) != NVAPI_OK ||
		    profile == nullptr) {
			NvdrsProfileV1 profile_info {};
			profile_info.version = MakeVersion<NvdrsProfileV1>(1);
			CopyUnicode(profile_info.profile_name, profile_name);
			const NvStatus st = fn_create_prof(session, &profile_info, &profile);
			if (st != NVAPI_OK || profile == nullptr) {
				LOGF("NvProfile: NvAPI_DRS_CreateProfile returned %d\n", st);
				return;
			}
			profile_created = true;
			dirty           = true;
		}

		NvdrsApplicationV1 app_info {};
		app_info.version       = MakeVersion<NvdrsApplicationV1>(1);
		app_info.is_predefined = 0;
		CopyUnicode(app_info.app_name, app_name);
		CopyUnicode(app_info.user_friendly_name, profile_name);
		const NvStatus app_st = fn_create_app(session, profile, &app_info);
		if (app_st == NVAPI_OK) {
			app_registered = true;
			dirty          = true;
		} else {
			LOGF("NvProfile: NvAPI_DRS_CreateApplication returned %d\n", app_st);
			return;
		}
	}

	NvdrsSettingV1 setting {};
	setting.version = MakeVersion<NvdrsSettingV1>(1);
	const NvStatus get_st = fn_get_setting(session, profile, SHADER_HEAP_SETTING_ID, &setting);
	const bool     existing_valid =
	    (get_st == NVAPI_OK && setting.setting_type == NVDRS_DWORD_TYPE);
	const uint32_t existing_value = existing_valid ? setting.current_value.dword_value : 0u;
	const auto     plan           = PlanShaderHeapSetting(existing_valid, existing_value);

	if (!plan.should_write && !dirty) {
		LOGF("NvProfile: NVIDIA shader-heap DRS setting already enabled (0x%08x)\n",
		     plan.desired_value);
		return;
	}

	if (plan.should_write) {
		NvdrsSettingV1 write_setting {};
		write_setting.version                   = MakeVersion<NvdrsSettingV1>(1);
		write_setting.setting_id                = SHADER_HEAP_SETTING_ID;
		write_setting.setting_type              = NVDRS_DWORD_TYPE;
		write_setting.setting_location          = NVDRS_CURRENT_PROFILE_LOCATION;
		write_setting.current_value.dword_value = plan.desired_value;
		if (const NvStatus set_st = fn_set_setting(session, profile, &write_setting);
		    set_st != NVAPI_OK) {
			LOGF("NvProfile: NvAPI_DRS_SetSetting(0x%08x=0x%08x) returned %d\n",
			     SHADER_HEAP_SETTING_ID, plan.desired_value, set_st);
			return;
		}
	}

	const NvStatus save_st = fn_save(session);
	if (save_st == NVAPI_ACCESS_DENIED) {
		LOGF("NvProfile: NvAPI_DRS_SaveSettings denied (-137); continuing without saving\n");
		return;
	}
	if (save_st != NVAPI_OK) {
		LOGF("NvProfile: NvAPI_DRS_SaveSettings returned %d\n", save_st);
		return;
	}
	LOGF("NvProfile: NVIDIA shader-heap DRS profile ready (setting=0x%08x, value=0x%08x, "
	     "created=%s, registered=%s)\n",
	     SHADER_HEAP_SETTING_ID, plan.desired_value, profile_created ? "true" : "false",
	     app_registered ? "true" : "false");
}

#endif // KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

} // namespace

ShaderHeapPlan PlanShaderHeapSetting(bool existing_valid, uint32_t existing_value) noexcept {
	if (!existing_valid) {
		return {.should_write = true, .desired_value = SHADER_HEAP_ENABLE_BIT};
	}
	const uint32_t desired = existing_value | SHADER_HEAP_ENABLE_BIT;
	return {.should_write = (desired != existing_value), .desired_value = desired};
}

std::array<uint16_t, UNICODE_STRING_MAX> EncodeUnicodeString(std::string_view text) noexcept {
	std::array<uint16_t, UNICODE_STRING_MAX> out {};
	const size_t count = std::min(text.size(), UNICODE_STRING_MAX - 1);
	for (size_t i = 0; i < count; ++i) {
		out[i] = static_cast<uint8_t>(text[i]);
	}
	out[count] = 0;
	return out;
}

void EnsureShaderHeapProfile() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	static std::once_flag once;
	std::call_once(once, EnsureShaderHeapProfileImpl);
#endif
}

} // namespace Libs::Graphics::NvProfile

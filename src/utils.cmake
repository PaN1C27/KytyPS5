# Keep the existing Linux IWYU warnings non-fatal.
set(KYTY_IWYU_COMMON "-Xiwyu;--cxx17ns;-Qunused-arguments")
if (LINUX)
	set(KYTY_IWYU_STRICT "")
else()
	set(KYTY_IWYU_STRICT ";-Werror")
endif()

function(include_what_you_use target dirs)
  if (CLANG AND ("${target}" IN_LIST KYTY_IWYU))
    find_program (CLANG_IWYU_EXE NAMES "include-what-you-use")
    if (CLANG_IWYU_EXE)
		set_target_properties(${target} PROPERTIES CXX_INCLUDE_WHAT_YOU_USE "${CLANG_IWYU_EXE};${KYTY_IWYU_COMMON}${KYTY_IWYU_STRICT}")
    endif()
  endif()
endfunction()

function(include_what_you_use_with_mappings target dirs mappings)
  if (CLANG AND ("${target}" IN_LIST KYTY_IWYU))
    find_program (CLANG_IWYU_EXE NAMES "include-what-you-use")
    if (CLANG_IWYU_EXE)
		foreach(map ${mappings})
			list(APPEND mapdirs ";-Xiwyu;--mapping_file=${map}")
		endforeach()
		set_target_properties(${target} PROPERTIES CXX_INCLUDE_WHAT_YOU_USE "${CLANG_IWYU_EXE};${mapdirs};${KYTY_IWYU_COMMON}${KYTY_IWYU_STRICT}")
    endif()
  endif()
endfunction()

function(clang_tidy_check target config headers dirs)
  if (KYTY_ENABLE_CLANG_TIDY AND CLANG AND ("${target}" IN_LIST KYTY_CLANG_TIDY) AND NOT KYTY_CLANG_CL)
    find_program (CLANG_TIDY_EXE NAMES "clang-tidy")
    if (CLANG_TIDY_EXE)
		set(std_arg "-extra-arg=-std=c++${CMAKE_CXX_STANDARD}")
		foreach(dir ${dirs})
			list(APPEND incdirs "-extra-arg=-I${dir}")
		endforeach()
		foreach(header ${headers})
			list(APPEND filter "(${header}.*)")
		endforeach()
		string(REPLACE ";" "|" filter "${filter}")
		if ("${config}" STREQUAL "")
			set_target_properties(${target} PROPERTIES CXX_CLANG_TIDY "${CLANG_TIDY_EXE};-warnings-as-errors=*;-header-filter=${filter};${std_arg};${incdirs}")	
		else()		
			set_target_properties(${target} PROPERTIES CXX_CLANG_TIDY "${CLANG_TIDY_EXE};-config=${config};-warnings-as-errors=*;-header-filter=${filter};${std_arg};${incdirs}")	
		endif()
    endif()
  endif()
endfunction()

function(kyty_apply_thin_lto target)
	if(NOT KYTY_ENABLE_LTO)
		return()
	endif()
	set(_kyty_lto_cfg "$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>")
	get_target_property(_kyty_target_type ${target} TYPE)
	if(_kyty_target_type STREQUAL "EXECUTABLE")
		set(_kyty_link_scope PRIVATE)
	else()
		set(_kyty_link_scope INTERFACE)
	endif()
	if(KYTY_CLANG_CL)
		target_compile_options(${target} PRIVATE "$<${_kyty_lto_cfg}:/clang:-flto=thin>")
		target_link_options(${target} ${_kyty_link_scope}
			"$<${_kyty_lto_cfg}:/opt:lldltojobs=all>"
			"$<${_kyty_lto_cfg}:/lldltocache:${CMAKE_BINARY_DIR}/thinlto_cache>"
		)
	elseif(CLANG AND (KYTY_LINKER STREQUAL LLD))
		target_compile_options(${target} PRIVATE "$<${_kyty_lto_cfg}:-flto=thin>")
		target_link_options(${target} ${_kyty_link_scope}
			"$<${_kyty_lto_cfg}:-flto=thin>"
			"$<${_kyty_lto_cfg}:-Wl,--thinlto-cache-dir=${CMAKE_BINARY_DIR}/thinlto_cache>"
		)
	endif()
endfunction()

function(kyty_apply_pgo target)
	if(NOT KYTY_PGO_MODE OR KYTY_PGO_MODE STREQUAL "OFF")
		return()
	endif()
	set(_kyty_pgo_cfg "$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>")
	get_target_property(_kyty_target_type ${target} TYPE)
	if(_kyty_target_type STREQUAL "EXECUTABLE")
		set(_kyty_link_scope PRIVATE)
	else()
		set(_kyty_link_scope INTERFACE)
	endif()
	if(KYTY_PGO_MODE STREQUAL "GENERATE")
		if(KYTY_CLANG_CL)
			if(NOT DEFINED _KYTY_CLANG_PROFILE_LIB OR NOT EXISTS "${_KYTY_CLANG_PROFILE_LIB}")
				execute_process(
					COMMAND "${CMAKE_CXX_COMPILER}" --print-resource-dir
					OUTPUT_VARIABLE _kyty_clang_res_dir
					OUTPUT_STRIP_TRAILING_WHITESPACE
					RESULT_VARIABLE _kyty_clang_res_rc
				)
				set(_kyty_profile_candidate "${_kyty_clang_res_dir}/lib/windows/clang_rt.profile-x86_64.lib")
				if(_kyty_clang_res_rc EQUAL 0 AND EXISTS "${_kyty_profile_candidate}")
					file(TO_CMAKE_PATH "${_kyty_profile_candidate}" _kyty_profile_lib_path)
					set(_KYTY_CLANG_PROFILE_LIB "${_kyty_profile_lib_path}" CACHE FILEPATH "LLVM clang-cl PGO profile runtime library" FORCE)
				else()
					message(FATAL_ERROR "KYTY_PGO_MODE=GENERATE requires clang_rt.profile-x86_64.lib (probed: '${_kyty_profile_candidate}')")
				endif()
			endif()
			target_compile_options(${target} PRIVATE "$<${_kyty_pgo_cfg}:/clang:-fprofile-instr-generate>")
			target_compile_definitions(${target} PRIVATE "$<${_kyty_pgo_cfg}:KYTY_PGO_GENERATE=1>")
			target_link_options(${target} ${_kyty_link_scope}
				"$<${_kyty_pgo_cfg}:${_KYTY_CLANG_PROFILE_LIB}>"
				"$<${_kyty_pgo_cfg}:/INCLUDE:__llvm_profile_runtime>"
			)
		elseif(CLANG)
			target_compile_options(${target} PRIVATE "$<${_kyty_pgo_cfg}:-fprofile-instr-generate>")
			target_compile_definitions(${target} PRIVATE "$<${_kyty_pgo_cfg}:KYTY_PGO_GENERATE=1>")
			target_link_options(${target} ${_kyty_link_scope} "$<${_kyty_pgo_cfg}:-fprofile-instr-generate>")
		endif()
	elseif(KYTY_PGO_MODE STREQUAL "USE")
		if(EXISTS "${KYTY_PGO_PROFILE_PATH}")
			if(KYTY_CLANG_CL)
				target_compile_options(${target} PRIVATE
					"$<${_kyty_pgo_cfg}:/clang:-fprofile-instr-use=${KYTY_PGO_PROFILE_PATH}>"
					"$<${_kyty_pgo_cfg}:/clang:-Wno-profile-instr-unprofiled>"
					"$<${_kyty_pgo_cfg}:/clang:-Wno-profile-instr-out-of-date>"
				)
			elseif(CLANG)
				target_compile_options(${target} PRIVATE
					"$<${_kyty_pgo_cfg}:-fprofile-instr-use=${KYTY_PGO_PROFILE_PATH}>"
					"$<${_kyty_pgo_cfg}:-Wno-profile-instr-unprofiled>"
					"$<${_kyty_pgo_cfg}:-Wno-profile-instr-out-of-date>"
				)
			endif()
		else()
			message(FATAL_ERROR "KYTY_PGO_MODE=USE requested, but profile file not found: ${KYTY_PGO_PROFILE_PATH}")
		endif()
	else()
		message(FATAL_ERROR "Invalid KYTY_PGO_MODE='${KYTY_PGO_MODE}' (expected OFF, GENERATE, or USE)")
	endif()
endfunction()

macro(config_compiler_and_linker)

set(KYTY_WARNINGS_ARE_ERRORS OFF)

set(KYTY_C_FLAGS "")
set(KYTY_CPP_FLAGS "")

# Apple's /usr/bin/ar does not understand @response-file syntax, and macOS has a
# large ARG_MAX so response files aren't needed. Note: the Ninja generator forces a
# response file whenever CMAKE_NINJA_FORCE_RESPONSE_FILE is *defined* (it tests
# definedness, not the value), so on Apple it must be fully unset, not set to 0.
if(APPLE)
	unset(CMAKE_NINJA_FORCE_RESPONSE_FILE CACHE)
else()
	SET(CMAKE_NINJA_FORCE_RESPONSE_FILE 1 CACHE INTERNAL "")
endif()

# Guest code runs natively and needs x86-64-v3 (AVX2, BMI2, FMA), so every host has it.
# No FMA contraction: a * b + c keeps both roundings.
if(KYTY_CLANG_CL)
	if(CMAKE_CXX_FLAGS MATCHES "/W[0-4]")
		string(REGEX REPLACE "/W[0-4]" "/W3" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
	else()
		set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W3")
	endif()
	
	string(REGEX REPLACE "/MD" "/MT" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
	string(REGEX REPLACE "/MD" "/MT" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
	string(REGEX REPLACE "/MD" "/MT" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
	string(REGEX REPLACE "/MD" "/MT" CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG}")
	string(REGEX REPLACE "/MD" "/MT" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
	string(REGEX REPLACE "/MD" "/MT" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
			
	set(KYTY_CPP_FLAGS "${KYTY_CPP_FLAGS} /utf-8 /Oy- /clang:-march=x86-64-v3 /clang:-ffp-contract=off /wd4244 /wd4305 /wd4800 /wd4345")
  
	if(KYTY_WARNINGS_ARE_ERRORS)
		#set(KYTY_CPP_FLAGS "${KYTY_CPP_FLAGS} /WX")
	    add_compile_options(/WX)
	endif()

	add_compile_options("$<$<CONFIG:Release>:/O2>")
	add_compile_options("$<$<CONFIG:Release>:/DNDEBUG>")
	add_compile_options("$<$<CONFIG:RelWithDebInfo>:/O2>")
	add_compile_options("$<$<CONFIG:RelWithDebInfo>:/DNDEBUG>")

	set(KYTY_C_FLAGS "${KYTY_CPP_FLAGS}")
	
elseif(CLANG OR GCC)

	if (CLANG)
	    set(KYTY_CPP_FLAGS "${KYTY_CPP_FLAGS} -fno-rtti -fno-exceptions -fcolor-diagnostics -finput-charset=UTF-8 -fexec-charset=UTF-8 -g -fno-strict-aliasing -fno-omit-frame-pointer -Wall -fmessage-length=0")
	    if (WIN32)
	    	set(KYTY_CPP_FLAGS "${KYTY_CPP_FLAGS} -static")
	    endif()
	else()
		set(KYTY_CPP_FLAGS "${KYTY_CPP_FLAGS} -fno-exceptions -fdiagnostics-color=always -finput-charset=UTF-8 -fexec-charset=UTF-8 -static-libgcc -static-libstdc++ -g -fno-strict-aliasing -fno-omit-frame-pointer -Wall -Wno-unused-value -fmessage-length=0")
	endif()
	set(KYTY_CPP_FLAGS "${KYTY_CPP_FLAGS} -march=x86-64-v3 -ffp-contract=off")
	
    if(KYTY_WARNINGS_ARE_ERRORS)
        #set(KYTY_CPP_FLAGS "${KYTY_CPP_FLAGS} -Werror")
	add_compile_options(-Werror)
    endif()	

	add_link_options("-g")
	
	unset(CMAKE_CXX_STANDARD_LIBRARIES CACHE)
	unset(CMAKE_C_STANDARD_LIBRARIES CACHE)
	
	set(KYTY_C_FLAGS "${KYTY_CPP_FLAGS}")
	
endif()

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${KYTY_C_FLAGS}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${KYTY_CPP_FLAGS}")

endmacro()

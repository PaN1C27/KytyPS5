file(GLOB_RECURSE _shader_files
	"${KYTY_SOURCE_DIR}/graphics/shader/*.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/*.hpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/*.inc"
)

foreach(_extra IN ITEMS
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineSerialization.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineCache.h"
)
	if(EXISTS "${_extra}")
		list(APPEND _shader_files "${_extra}")
	endif()
endforeach()

list(REMOVE_DUPLICATES _shader_files)
list(SORT _shader_files)

set(_manifest "")
foreach(_file IN LISTS _shader_files)
	file(RELATIVE_PATH _rel "${KYTY_SOURCE_DIR}" "${_file}")
	file(SHA256 "${_file}" _hash)
	string(APPEND _manifest "${_rel}:${_hash}\n")
endforeach()

string(SHA256 _digest "${_manifest}")
string(SUBSTRING "${_digest}" 0 16 KYTY_SHADER_SOURCE_STAMP)
if(KYTY_SHADER_SOURCE_STAMP STREQUAL "" OR KYTY_SHADER_SOURCE_STAMP STREQUAL "0000000000000000")
	set(KYTY_SHADER_SOURCE_STAMP "0000000000000001")
endif()

configure_file("${INPUT_FILE}" "${OUTPUT_FILE}")

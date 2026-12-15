  // A wave32 BVH traversal with one bvh64 intersection per iteration and a per-lane LDS stack
  // (height in bits 0..15, byte address in bits 16..31). TLAS leaves test instance mask bit 2 and
  // enter the BLAS with the world-to-object ray at +8; BLAS leaves walk prim record lists. A
  // candidate is opaque by record word 1 bit 30 or instance flag bit 0 unless flag bit 1 is set,
  // an any-hit keeps non-opaque ones with u >= 0.25, and the closest kept one commits. s[0:3] is
  // the output buffer and s[4:5] a table {u64 TLAS header, u64 rays}: lane i traces ray i
  // {origin, t_max, direction, -} and writes {t, u, v, prim record word 1, instance user data at
  // +112, iterations} at 32 * i.
  static std::vector<u32> RayQueryTraversalProgram() {
    return {
        // clang-format off
        0xf4080802u, 0xfa000000u, // s_load_dwordx4 s[32:35], s[4:5], 0x0
        0xbf8cc07fu, // s_waitcnt lgkmcnt(0)
        0xbe820320u, // s_mov_b32 s2, s32
        0xbe830321u, // s_mov_b32 s3, s33
        0xf4040201u, 0xfa000028u, // s_load_dwordx2 s[8:9], s[2:3], 0x28
        0x34020085u, // v_lshlrev_b32 v1, 5, v0
        0x7e060223u, // v_mov_b32 v3, s35
        0xd70f6a02u, 0x02020222u, // v_add_co_u32 v2, vcc_lo, s34, v1
        0x50060680u, // v_add_co_ci_u32 v3, vcc_lo, 0, v3, vcc_lo
        0xdc388000u, 0x287d0002u, // global_load_dwordx4 v[40:43], v[2:3], off
        0xdc388010u, 0x2c7d0002u, // global_load_dwordx4 v[44:47], v[2:3], off offset:16
        0xbf8c0070u, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0x800a0802u, // s_add_u32 s10, s2, s8
        0x820b0903u, // s_addc_u32 s11, s3, s9
        0xbe8c0380u, // s_mov_b32 s12, 0
        0xbe8d03ffu, 0x80000000u, // s_mov_b32 s13, 0x80000000
        0xbe8e03c1u, // s_mov_b32 s14, -1
        0xbe8f03ffu, 0x810003ffu, // s_mov_b32 s15, 0x810003ff
        0xbe90037eu, // s_mov_b32 s16, exec_lo
        0x7e1e0202u, // v_mov_b32 v15, s2
        0x7e200203u, // v_mov_b32 v16, s3
        0x7e2202a5u, // v_mov_b32 v17, 37
        0x7e0a032bu, // v_mov_b32 v5, v43
        0x7e0c0328u, // v_mov_b32 v6, v40
        0x7e0e0329u, // v_mov_b32 v7, v41
        0x7e10032au, // v_mov_b32 v8, v42
        0x7e12032cu, // v_mov_b32 v9, v44
        0x7e14032du, // v_mov_b32 v10, v45
        0x7e16032eu, // v_mov_b32 v11, v46
        0x34260092u, // v_lshlrev_b32 v19, 18, v0
        0x7e2802c1u, // v_mov_b32 v20, -1
        0x7e340280u, // v_mov_b32 v26, 0
        0x7e360280u, // v_mov_b32 v27, 0
        0x7e3802c1u, // v_mov_b32 v28, -1
        0x7e3a0280u, // v_mov_b32 v29, 0
        0x7e3c0280u, // v_mov_b32 v30, 0
        0x7e3e0280u, // v_mov_b32 v31, 0
        // loop:
        0xd7000024u, 0x02021e83u, // v_lshrrev_b64 v[36:37], 3, v[15:16]
        0xd70f6a03u, 0x02024911u, // v_add_co_u32 v3, vcc_lo, v17, v36
        0x50084a80u, // v_add_co_ci_u32 v4, vcc_lo, 0, v37, vcc_lo
        0x7e185509u, // v_rcp_f32 v12, v9
        0x7e1a550au, // v_rcp_f32 v13, v10
        0x7e1c550bu, // v_rcp_f32 v14, v11
        0xf19c9f01u, 0x00032003u, // image_bvh64_intersect_ray v[32:35], v[3:14], s[12:15]
        0xbf8c3f70u, // s_waitcnt vmcnt(0)
        0x4a3e3e81u, // v_add_nc_u32 v31, 1, v31
        0x36482287u, // v_and_b32 v36, 7, v17
        0xd4c10014u, 0x02024883u, // v_cmp_lt_u32 s20, 3, v36
        0xbe953c14u, // s_and_saveexec_b32 s21, s20
        0x7d8a46c1u, // v_cmp_ne_u32 vcc_lo, -1, v35
        0xbe963c6au, // s_and_saveexec_b32 s22, vcc_lo
        0x2c4a2690u, // v_lshrrev_b32 v37, 16, v19
        0xd8340000u, 0x00002325u, // ds_write_b32 v37, v35
        0x4a2626ffu, 0x00200001u, // v_add_nc_u32 v19, 0x200001, v19
        0xbefe0316u, // s_mov_b32 exec_lo, s22
        0x7d8a44c1u, // v_cmp_ne_u32 vcc_lo, -1, v34
        0xbe963c6au, // s_and_saveexec_b32 s22, vcc_lo
        0x2c4a2690u, // v_lshrrev_b32 v37, 16, v19
        0xd8340000u, 0x00002225u, // ds_write_b32 v37, v34
        0x4a2626ffu, 0x00200001u, // v_add_nc_u32 v19, 0x200001, v19
        0xbefe0316u, // s_mov_b32 exec_lo, s22
        0x7d8a42c1u, // v_cmp_ne_u32 vcc_lo, -1, v33
        0xbe963c6au, // s_and_saveexec_b32 s22, vcc_lo
        0x2c4a2690u, // v_lshrrev_b32 v37, 16, v19
        0xd8340000u, 0x00002125u, // ds_write_b32 v37, v33
        0x4a2626ffu, 0x00200001u, // v_add_nc_u32 v19, 0x200001, v19
        0xbefe0316u, // s_mov_b32 exec_lo, s22
        0x7e4c0320u, // v_mov_b32 v38, v32
        0x8a7e7e15u, // s_andn2_b32 exec_lo, s21, exec_lo
        0x7e485521u, // v_rcp_f32 v36, v33
        0x104a4920u, // v_mul_f32 v37, v32, v36
        0x10604922u, // v_mul_f32 v48, v34, v36
        0x10624923u, // v_mul_f32 v49, v35, v36
        0xbe97037eu, // s_mov_b32 s23, exec_lo
        0x7c2c4b05u, // v_cmpx_ge_f32 v5, v37
        0x2c48249eu, // v_lshrrev_b32 v36, 30, v18
        0x38482b24u, // v_or_b32 v36, v36, v21
        0x36484881u, // v_and_b32 v36, 1, v36
        0x364e2a82u, // v_and_b32 v39, 2, v21
        0xd4c50018u, 0x02024880u, // v_cmp_ne_u32 s24, 0, v36
        0x7d844e80u, // v_cmp_eq_u32 vcc_lo, 0, v39
        0x87186a18u, // s_and_b32 s24, s24, vcc_lo
        0x7c0660ffu, 0x3e800000u, // v_cmp_le_f32 vcc_lo, 0x3e800000, v48
        0x886a6a18u, // s_or_b32 vcc_lo, s24, vcc_lo
        0x877e6a7eu, // s_and_b32 exec_lo, exec_lo, vcc_lo
        0x7e0a0325u, // v_mov_b32 v5, v37
        0x7e340330u, // v_mov_b32 v26, v48
        0x7e360331u, // v_mov_b32 v27, v49
        0x7e380312u, // v_mov_b32 v28, v18
        0x7e3a0316u, // v_mov_b32 v29, v22
        0x7e3c0317u, // v_mov_b32 v30, v23
        0xbefe0317u, // s_mov_b32 exec_lo, s23
        0x344e3083u, // v_lshlrev_b32 v39, 3, v24
        0x7e4c02c1u, // v_mov_b32 v38, -1
        0x7d262480u, // v_cmpx_le_i32 0, v18
        0x7e4c0327u, // v_mov_b32 v38, v39
        0xbefe0315u, // s_mov_b32 exec_lo, s21
        0x364826ffu, 0x0000ffffu, // v_and_b32 v36, 0xffff, v19
        0xd4c20018u, 0x02024cc1u, // v_cmp_eq_u32 s24, -1, v38
        0x7d844880u, // v_cmp_eq_u32 vcc_lo, 0, v36
        0x876a6a18u, // s_and_b32 vcc_lo, s24, vcc_lo
        0x8a7e6a7eu, // s_andn2_b32 exec_lo, exec_lo, vcc_lo
        0xbe993c18u, // s_and_saveexec_b32 s25, s24
        0x4a2626ffu, 0xffdfffffu, // v_add_nc_u32 v19, 0xffdfffff, v19
        0x2c4a2690u, // v_lshrrev_b32 v37, 16, v19
        0xd8d80000u, 0x26000025u, // ds_read_b32 v38, v37
        0x7d842924u, // v_cmp_eq_u32 vcc_lo, v36, v20
        0xbe9a3c6au, // s_and_saveexec_b32 s26, vcc_lo
        0x7e1e0202u, // v_mov_b32 v15, s2
        0x7e200203u, // v_mov_b32 v16, s3
        0x7e2802c1u, // v_mov_b32 v20, -1
        0x7e0c0328u, // v_mov_b32 v6, v40
        0x7e0e0329u, // v_mov_b32 v7, v41
        0x7e10032au, // v_mov_b32 v8, v42
        0x7e12032cu, // v_mov_b32 v9, v44
        0x7e14032du, // v_mov_b32 v10, v45
        0x7e16032eu, // v_mov_b32 v11, v46
        0xbefe031au, // s_mov_b32 exec_lo, s26
        0xbefe0319u, // s_mov_b32 exec_lo, s25
        0xbf8cc07fu, // s_waitcnt lgkmcnt(0)
        0x7e220326u, // v_mov_b32 v17, v38
        0x36484c87u, // v_and_b32 v36, 7, v38
        0x7d8c4883u, // v_cmp_ge_u32 vcc_lo, 3, v36
        0xbe993c6au, // s_and_saveexec_b32 s25, vcc_lo
        0xd4c5001au, 0x020228c1u, // v_cmp_ne_u32 s26, -1, v20
        0xbe9b3c1au, // s_and_saveexec_b32 s27, s26
        0x36484cc8u, // v_and_b32 v36, -8, v38
        0x2c4a4c83u, // v_lshrrev_b32 v37, 3, v38
        0xd70f6a32u, 0x02021f24u, // v_add_co_u32 v50, vcc_lo, v36, v15
        0x50662080u, // v_add_co_ci_u32 v51, vcc_lo, 0, v16, vcc_lo
        0x4a304a81u, // v_add_nc_u32 v24, 1, v37
        0xdc348000u, 0x117d0032u, // global_load_dwordx2 v[17:18], v[50:51], off
        0x8a7e7e1bu, // s_andn2_b32 exec_lo, s27, exec_lo
        0x2c484c83u, // v_lshrrev_b32 v36, 3, v38
        0x7e4a0280u, // v_mov_b32 v37, 0
        0xd6ff0024u, 0x02024887u, // v_lshlrev_b64 v[36:37], 7, v[36:37]
        0xd70f6a34u, 0x0202480au, // v_add_co_u32 v52, vcc_lo, s10, v36
        0x506a4a0bu, // v_add_co_ci_u32 v53, vcc_lo, s11, v37, vcc_lo
        0x7e220286u, // v_mov_b32 v17, 6
        0xdc348038u, 0x367d0034u, // global_load_dwordx2 v[54:55], v[52:53], off offset:56
        0xbf8c3f70u, // s_waitcnt vmcnt(0)
        0x34486e95u, // v_lshlrev_b32 v36, 21, v55
        0x7d284880u, // v_cmpx_gt_i32 0, v36
        0xdc348000u, 0x0f7d0034u, // global_load_dwordx2 v[15:16], v[52:53], off
        0xdc388008u, 0x387d0034u, // global_load_dwordx4 v[56:59], v[52:53], off offset:8
        0xdc388018u, 0x3c7d0034u, // global_load_dwordx4 v[60:63], v[52:53], off offset:24
        0xdc388028u, 0x407d0034u, // global_load_dwordx4 v[64:67], v[52:53], off offset:40
        0x362826ffu, 0x0000ffffu, // v_and_b32 v20, 0xffff, v19
        0x7e2a0337u, // v_mov_b32 v21, v55
        0x7e2c0334u, // v_mov_b32 v22, v52
        0x7e2e0335u, // v_mov_b32 v23, v53
        0x7e220336u, // v_mov_b32 v17, v54
        0xbf8c3f70u, // s_waitcnt vmcnt(0)
        0xd54b0006u, 0x05065138u, // v_fma_f32 v6, v56, v40, v65
        0x560c533bu, // v_fmac_f32 v6, v59, v41
        0x560c553eu, // v_fmac_f32 v6, v62, v42
        0xd54b0007u, 0x050a5139u, // v_fma_f32 v7, v57, v40, v66
        0x560e533cu, // v_fmac_f32 v7, v60, v41
        0x560e553fu, // v_fmac_f32 v7, v63, v42
        0xd54b0008u, 0x050e513au, // v_fma_f32 v8, v58, v40, v67
        0x5610533du, // v_fmac_f32 v8, v61, v41
        0x56105540u, // v_fmac_f32 v8, v64, v42
        0x10125938u, // v_mul_f32 v9, v56, v44
        0x56125b3bu, // v_fmac_f32 v9, v59, v45
        0x56125d3eu, // v_fmac_f32 v9, v62, v46
        0x10145939u, // v_mul_f32 v10, v57, v44
        0x56145b3cu, // v_fmac_f32 v10, v60, v45
        0x56145d3fu, // v_fmac_f32 v10, v63, v46
        0x1016593au, // v_mul_f32 v11, v58, v44
        0x56165b3du, // v_fmac_f32 v11, v61, v45
        0x56165d40u, // v_fmac_f32 v11, v64, v46
        0xbefe0319u, // s_mov_b32 exec_lo, s25
        0xbf89ff5au, // s_cbranch_execnz loop
        0xbefe0310u, // s_mov_b32 exec_lo, s16
        0x7e5802c1u, // v_mov_b32 v44, -1
        0x7d8a38c1u, // v_cmp_ne_u32 vcc_lo, -1, v28
        0xbe913c6au, // s_and_saveexec_b32 s17, vcc_lo
        0xdc308070u, 0x2c7d001du, // global_load_dword v44, v[29:30], off offset:112
        0xbf8c3f70u, // s_waitcnt vmcnt(0)
        0xbefe0311u, // s_mov_b32 exec_lo, s17
        0x7e500305u, // v_mov_b32 v40, v5
        0x7e52031au, // v_mov_b32 v41, v26
        0x7e54031bu, // v_mov_b32 v42, v27
        0x7e56031cu, // v_mov_b32 v43, v28
        0x7e5a031fu, // v_mov_b32 v45, v31
        0xe0781000u, 0x80002801u, // buffer_store_dwordx4 v[40:43], v1, s[0:3], 0 offen
        0xe0741010u, 0x80002c01u, // buffer_store_dwordx2 v[44:45], v1, s[0:3], 0 offen offset:16
        0xbf810000u, // s_endpgm
        // clang-format on
    };
  }

  // That traversal in wave64 over 64 lanes (LDS stacks advance 256 bytes per level). It loads the
  // instance BLAS with the root link and moves it into the next header under the mask test.
  static std::vector<u32> RayQueryTraversalProgram64() {
    return {
        // clang-format off
        0xf4080802u, 0xfa000000u, // s_load_dwordx4 s[32:35], s[4:5], 0x0
        0xbf8cc07fu, // s_waitcnt lgkmcnt(0)
        0xbe820320u, // s_mov_b32 s2, s32
        0xbe830321u, // s_mov_b32 s3, s33
        0xf4040201u, 0xfa000028u, // s_load_dwordx2 s[8:9], s[2:3], 0x28
        0x34020085u, // v_lshlrev_b32 v1, 5, v0
        0x7e060223u, // v_mov_b32 v3, s35
        0xd70f6a02u, 0x02020222u, // v_add_co_u32 v2, vcc_lo, s34, v1
        0x50060680u, // v_add_co_ci_u32 v3, vcc_lo, 0, v3, vcc_lo
        0xdc388000u, 0x287d0002u, // global_load_dwordx4 v[40:43], v[2:3], off
        0xdc388010u, 0x2c7d0002u, // global_load_dwordx4 v[44:47], v[2:3], off offset:16
        0xbf8c0070u, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0x800a0802u, // s_add_u32 s10, s2, s8
        0x820b0903u, // s_addc_u32 s11, s3, s9
        0xbe8c0380u, // s_mov_b32 s12, 0
        0xbe8d03ffu, 0x80000000u, // s_mov_b32 s13, 0x80000000
        0xbe8e03c1u, // s_mov_b32 s14, -1
        0xbe8f03ffu, 0x810003ffu, // s_mov_b32 s15, 0x810003ff
        0xbea8047eu, // s_mov_b64 s[40:41], exec
        0x7e1e0202u, // v_mov_b32 v15, s2
        0x7e200203u, // v_mov_b32 v16, s3
        0x7e2202a5u, // v_mov_b32 v17, 37
        0x7e0a032bu, // v_mov_b32 v5, v43
        0x7e0c0328u, // v_mov_b32 v6, v40
        0x7e0e0329u, // v_mov_b32 v7, v41
        0x7e10032au, // v_mov_b32 v8, v42
        0x7e12032cu, // v_mov_b32 v9, v44
        0x7e14032du, // v_mov_b32 v10, v45
        0x7e16032eu, // v_mov_b32 v11, v46
        0x34260092u, // v_lshlrev_b32 v19, 18, v0
        0x7e2802c1u, // v_mov_b32 v20, -1
        0x7e340280u, // v_mov_b32 v26, 0
        0x7e360280u, // v_mov_b32 v27, 0
        0x7e3802c1u, // v_mov_b32 v28, -1
        0x7e3a0280u, // v_mov_b32 v29, 0
        0x7e3c0280u, // v_mov_b32 v30, 0
        0x7e3e0280u, // v_mov_b32 v31, 0
        // loop:
        0xd7000024u, 0x02021e83u, // v_lshrrev_b64 v[36:37], 3, v[15:16]
        0xd70f6a03u, 0x02024911u, // v_add_co_u32 v3, vcc_lo, v17, v36
        0x50084a80u, // v_add_co_ci_u32 v4, vcc_lo, 0, v37, vcc_lo
        0x7e185509u, // v_rcp_f32 v12, v9
        0x7e1a550au, // v_rcp_f32 v13, v10
        0x7e1c550bu, // v_rcp_f32 v14, v11
        0xf19c9f01u, 0x00032003u, // image_bvh64_intersect_ray v[32:35], v[3:14], s[12:15]
        0xbf8c3f70u, // s_waitcnt vmcnt(0)
        0x4a3e3e81u, // v_add_nc_u32 v31, 1, v31
        0x36482287u, // v_and_b32 v36, 7, v17
        0xd4c1002au, 0x02024883u, // v_cmp_lt_u32 s[42:43], 3, v36
        0xbeac242au, // s_and_saveexec_b64 s[44:45], s[42:43]
        0x7d8a46c1u, // v_cmp_ne_u32 vcc_lo, -1, v35
        0xbeae246au, // s_and_saveexec_b64 s[46:47], vcc
        0x2c4a2690u, // v_lshrrev_b32 v37, 16, v19
        0xd8340000u, 0x00002325u, // ds_write_b32 v37, v35
        0x4a2626ffu, 0x01000001u, // v_add_nc_u32 v19, 0x1000001, v19
        0xbefe042eu, // s_mov_b64 exec, s[46:47]
        0x7d8a44c1u, // v_cmp_ne_u32 vcc_lo, -1, v34
        0xbeae246au, // s_and_saveexec_b64 s[46:47], vcc
        0x2c4a2690u, // v_lshrrev_b32 v37, 16, v19
        0xd8340000u, 0x00002225u, // ds_write_b32 v37, v34
        0x4a2626ffu, 0x01000001u, // v_add_nc_u32 v19, 0x1000001, v19
        0xbefe042eu, // s_mov_b64 exec, s[46:47]
        0x7d8a42c1u, // v_cmp_ne_u32 vcc_lo, -1, v33
        0xbeae246au, // s_and_saveexec_b64 s[46:47], vcc
        0x2c4a2690u, // v_lshrrev_b32 v37, 16, v19
        0xd8340000u, 0x00002125u, // ds_write_b32 v37, v33
        0x4a2626ffu, 0x01000001u, // v_add_nc_u32 v19, 0x1000001, v19
        0xbefe042eu, // s_mov_b64 exec, s[46:47]
        0x7e4c0320u, // v_mov_b32 v38, v32
        0x8afe7e2cu, // s_andn2_b64 exec, s[44:45], exec
        0x7e485521u, // v_rcp_f32 v36, v33
        0x104a4920u, // v_mul_f32 v37, v32, v36
        0x10604922u, // v_mul_f32 v48, v34, v36
        0x10624923u, // v_mul_f32 v49, v35, v36
        0xbeb0047eu, // s_mov_b64 s[48:49], exec
        0x7c2c4b05u, // v_cmpx_ge_f32 v5, v37
        0x2c48249eu, // v_lshrrev_b32 v36, 30, v18
        0x38482b24u, // v_or_b32 v36, v36, v21
        0x36484881u, // v_and_b32 v36, 1, v36
        0x364e2a82u, // v_and_b32 v39, 2, v21
        0xd4c50032u, 0x02024880u, // v_cmp_ne_u32 s[50:51], 0, v36
        0x7d844e80u, // v_cmp_eq_u32 vcc_lo, 0, v39
        0x87b26a32u, // s_and_b64 s[50:51], s[50:51], vcc
        0x7c0660ffu, 0x3e800000u, // v_cmp_le_f32 vcc_lo, 0x3e800000, v48
        0x88ea6a32u, // s_or_b64 vcc, s[50:51], vcc
        0x87fe6a7eu, // s_and_b64 exec, exec, vcc
        0x7e0a0325u, // v_mov_b32 v5, v37
        0x7e340330u, // v_mov_b32 v26, v48
        0x7e360331u, // v_mov_b32 v27, v49
        0x7e380312u, // v_mov_b32 v28, v18
        0x7e3a0316u, // v_mov_b32 v29, v22
        0x7e3c0317u, // v_mov_b32 v30, v23
        0xbefe0430u, // s_mov_b64 exec, s[48:49]
        0x344e3083u, // v_lshlrev_b32 v39, 3, v24
        0x7e4c02c1u, // v_mov_b32 v38, -1
        0x7d262480u, // v_cmpx_le_i32 0, v18
        0x7e4c0327u, // v_mov_b32 v38, v39
        0xbefe042cu, // s_mov_b64 exec, s[44:45]
        0x364826ffu, 0x0000ffffu, // v_and_b32 v36, 0xffff, v19
        0xd4c20032u, 0x02024cc1u, // v_cmp_eq_u32 s[50:51], -1, v38
        0x7d844880u, // v_cmp_eq_u32 vcc_lo, 0, v36
        0x87ea6a32u, // s_and_b64 vcc, s[50:51], vcc
        0x8afe6a7eu, // s_andn2_b64 exec, exec, vcc
        0xbeb42432u, // s_and_saveexec_b64 s[52:53], s[50:51]
        0x4a2626ffu, 0xfeffffffu, // v_add_nc_u32 v19, 0xfeffffff, v19
        0x2c4a2690u, // v_lshrrev_b32 v37, 16, v19
        0xd8d80000u, 0x26000025u, // ds_read_b32 v38, v37
        0x7d842924u, // v_cmp_eq_u32 vcc_lo, v36, v20
        0xbeb6246au, // s_and_saveexec_b64 s[54:55], vcc
        0x7e1e0202u, // v_mov_b32 v15, s2
        0x7e200203u, // v_mov_b32 v16, s3
        0x7e2802c1u, // v_mov_b32 v20, -1
        0x7e0c0328u, // v_mov_b32 v6, v40
        0x7e0e0329u, // v_mov_b32 v7, v41
        0x7e10032au, // v_mov_b32 v8, v42
        0x7e12032cu, // v_mov_b32 v9, v44
        0x7e14032du, // v_mov_b32 v10, v45
        0x7e16032eu, // v_mov_b32 v11, v46
        0xbefe0436u, // s_mov_b64 exec, s[54:55]
        0xbefe0434u, // s_mov_b64 exec, s[52:53]
        0xbf8cc07fu, // s_waitcnt lgkmcnt(0)
        0x7e220326u, // v_mov_b32 v17, v38
        0x36484c87u, // v_and_b32 v36, 7, v38
        0x7d8c4883u, // v_cmp_ge_u32 vcc_lo, 3, v36
        0xbeb4246au, // s_and_saveexec_b64 s[52:53], vcc
        0xd4c50036u, 0x020228c1u, // v_cmp_ne_u32 s[54:55], -1, v20
        0xbeb82436u, // s_and_saveexec_b64 s[56:57], s[54:55]
        0x36484cc8u, // v_and_b32 v36, -8, v38
        0x2c4a4c83u, // v_lshrrev_b32 v37, 3, v38
        0xd70f6a32u, 0x02021f24u, // v_add_co_u32 v50, vcc_lo, v36, v15
        0x50662080u, // v_add_co_ci_u32 v51, vcc_lo, 0, v16, vcc_lo
        0x4a304a81u, // v_add_nc_u32 v24, 1, v37
        0xdc348000u, 0x117d0032u, // global_load_dwordx2 v[17:18], v[50:51], off
        0x8afe7e38u, // s_andn2_b64 exec, s[56:57], exec
        0x2c484c83u, // v_lshrrev_b32 v36, 3, v38
        0x7e4a0280u, // v_mov_b32 v37, 0
        0xd6ff0024u, 0x02024887u, // v_lshlrev_b64 v[36:37], 7, v[36:37]
        0xd70f6a34u, 0x0202480au, // v_add_co_u32 v52, vcc_lo, s10, v36
        0x506a4a0bu, // v_add_co_ci_u32 v53, vcc_lo, s11, v37, vcc_lo
        0x7e220286u, // v_mov_b32 v17, 6
        0xdc348038u, 0x367d0034u, // global_load_dwordx2 v[54:55], v[52:53], off offset:56
        0xdc348000u, 0x447d0034u, // global_load_dwordx2 v[68:69], v[52:53], off
        0xbf8c3f70u, // s_waitcnt vmcnt(0)
        0x34486e95u, // v_lshlrev_b32 v36, 21, v55
        0x7d284880u, // v_cmpx_gt_i32 0, v36
        0x7e1e0344u, // v_mov_b32 v15, v68
        0x7e200345u, // v_mov_b32 v16, v69
        0xdc388008u, 0x387d0034u, // global_load_dwordx4 v[56:59], v[52:53], off offset:8
        0xdc388018u, 0x3c7d0034u, // global_load_dwordx4 v[60:63], v[52:53], off offset:24
        0xdc388028u, 0x407d0034u, // global_load_dwordx4 v[64:67], v[52:53], off offset:40
        0x362826ffu, 0x0000ffffu, // v_and_b32 v20, 0xffff, v19
        0x7e2a0337u, // v_mov_b32 v21, v55
        0x7e2c0334u, // v_mov_b32 v22, v52
        0x7e2e0335u, // v_mov_b32 v23, v53
        0x7e220336u, // v_mov_b32 v17, v54
        0xbf8c3f70u, // s_waitcnt vmcnt(0)
        0xd54b0006u, 0x05065138u, // v_fma_f32 v6, v56, v40, v65
        0x560c533bu, // v_fmac_f32 v6, v59, v41
        0x560c553eu, // v_fmac_f32 v6, v62, v42
        0xd54b0007u, 0x050a5139u, // v_fma_f32 v7, v57, v40, v66
        0x560e533cu, // v_fmac_f32 v7, v60, v41
        0x560e553fu, // v_fmac_f32 v7, v63, v42
        0xd54b0008u, 0x050e513au, // v_fma_f32 v8, v58, v40, v67
        0x5610533du, // v_fmac_f32 v8, v61, v41
        0x56105540u, // v_fmac_f32 v8, v64, v42
        0x10125938u, // v_mul_f32 v9, v56, v44
        0x56125b3bu, // v_fmac_f32 v9, v59, v45
        0x56125d3eu, // v_fmac_f32 v9, v62, v46
        0x10145939u, // v_mul_f32 v10, v57, v44
        0x56145b3cu, // v_fmac_f32 v10, v60, v45
        0x56145d3fu, // v_fmac_f32 v10, v63, v46
        0x1016593au, // v_mul_f32 v11, v58, v44
        0x56165b3du, // v_fmac_f32 v11, v61, v45
        0x56165d40u, // v_fmac_f32 v11, v64, v46
        0xbefe0434u, // s_mov_b64 exec, s[52:53]
        0xbf89ff58u, // s_cbranch_execnz loop
        0xbefe0428u, // s_mov_b64 exec, s[40:41]
        0x7e5802c1u, // v_mov_b32 v44, -1
        0x7d8a38c1u, // v_cmp_ne_u32 vcc_lo, -1, v28
        0xbeba246au, // s_and_saveexec_b64 s[58:59], vcc
        0xdc308070u, 0x2c7d001du, // global_load_dword v44, v[29:30], off offset:112
        0xbf8c3f70u, // s_waitcnt vmcnt(0)
        0xbefe043au, // s_mov_b64 exec, s[58:59]
        0x7e500305u, // v_mov_b32 v40, v5
        0x7e52031au, // v_mov_b32 v41, v26
        0x7e54031bu, // v_mov_b32 v42, v27
        0x7e56031cu, // v_mov_b32 v43, v28
        0x7e5a031fu, // v_mov_b32 v45, v31
        0xe0781000u, 0x80002801u, // buffer_store_dwordx4 v[40:43], v1, s[0:3], 0 offen
        0xe0741010u, 0x80002c01u, // buffer_store_dwordx2 v[44:45], v1, s[0:3], 0 offen offset:16
        0xbf810000u, // s_endpgm
        // clang-format on
    };
  }

  void CheckRayQueryTraversal() {
    constexpr const char *name = "RayQueryTraversal";
    static constexpr ShaderProfile profile{.maintenance8 = true, .ray_query = true};
    const auto program = RayQueryTraversalProgram();

    // The pass leaves alone a commit that also writes LDS, a body that can break out of the loop,
    // a BLAS that enters the next header outside the mask test, and a pixel shader.
    const auto traced = [&](std::span<const u32> code, ShaderType stage, u32 wave = 32) {
      ShaderComputeInputInfo compute{};
      compute.wave_size = wave;
      compute.host_subgroup_size = 32;
      compute.threads_num[0] = 8;
      compute.threads_num[1] = compute.threads_num[2] = 1;
      compute.thread_ids_num = 1;
      compute.lds_size_dwords = 128;
      ShaderPixelInputInfo pixel{};
      const std::array<u32, 64> user_data{};
      ShaderRecompiler::CompileOptions options;
      options.stage = stage;
      options.wave_size = wave;
      options.profile = &profile;
      options.user_data = user_data;
      if (stage == ShaderType::Compute) {
        options.input_info.compute = &compute;
      } else {
        options.input_info.pixel = &pixel;
      }
      auto translated = ShaderRecompiler::TranslateProgram(code, options);
      ShaderRecompiler::IR::ResourceSpecialization specialization;
      specialization.buffers.resize(translated.program.info.buffers.size());
      return ShaderRecompiler::CompileProgram(std::move(translated), options, specialization)
          .program.info.ray_query;
    };
    const auto at = [&](u32 word) {
      return static_cast<size_t>(std::ranges::find(program, word) - program.begin());
    };
    auto stores = program;
    const auto commit = at(0x7e340330u); // v_mov_b32 v26, v48; v_mov_b32 v27, v49
    stores[commit] = EncodeDs0(0x0d);
    stores[commit + 1] = EncodeDs1(0, 37, 37); // ds_write_b32 v37, v37
    auto breaks = program;
    const auto count = at(0x4a3e3e81u); // v_add_nc_u32 v31, 1, v31
    // s_cbranch_scc1 to s_mov_b32 exec_lo, s16 after the loop.
    breaks[count] = EncodeSopp(0x05, static_cast<u32>(at(0xbefe0310u) - count - 1));
    // Header word 0 takes the BLAS before the mask test, which moves it into an output register.
    auto elsewhere = RayQueryTraversalProgram64();
    const auto mask = std::ranges::find(elsewhere, 0x7d284880u); // v_cmpx_gt_i32 0, v36
    mask[-2] = 0x7e1e0344u; // v_mov_b32 v15, v68 for s_waitcnt vmcnt(0)
    mask[1] = 0x7e8c0344u;  // v_mov_b32 v70, v68 for v_mov_b32 v15, v68
    // buffer_store_dword v70, v1, s[0:3], 0 offen offset:24 before s_endpgm
    elsewhere.insert(elsewhere.end() - 1, {0xe0701018u, 0x80004601u});
    Require(name, "recognized loop", traced(program, ShaderType::Compute),
            "the traversal loop was not driven by a ray query");
    Require(name, "stores", !traced(stores, ShaderType::Compute),
            "a loop with a store outside its box path was driven by a ray query");
    Require(name, "break", !traced(breaks, ShaderType::Compute),
            "a loop with a second exit was driven by a ray query");
    Require(name, "mask test", !traced(elsewhere, ShaderType::Compute, 64),
            "a mask test the next header does not take culled the instances");
    Require(name, "pixel shader", !traced(program, ShaderType::Pixel),
            "a pixel shader traversal was driven by a ray query");

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
    // The console reports a loop the pass leaves alone, not a loop-free intersection.
    const auto reported = [&](std::span<const u32> code) {
      std::fflush(stdout);
      const int console = dup(STDOUT_FILENO);
      auto *capture = std::tmpfile();
      dup2(fileno(capture), STDOUT_FILENO);
      traced(code, ShaderType::Compute);
      std::fflush(stdout);
      dup2(console, STDOUT_FILENO);
      close(console);
      std::rewind(capture);
      std::string text(4096, '\0');
      text.resize(std::fread(text.data(), 1, text.size(), capture));
      std::fclose(capture);
      return text.find("BVH traversal left to emulation") != std::string::npos;
    };
    auto once = program;
    once[at(0xbf89ff5au)] = 0xbf800000u; // s_nop 0 for s_cbranch_execnz loop
    Require(name, "unrecognized loop", reported(stores),
            "a loop the pass left alone was not reported");
    Require(name, "loop-free", !reported(once), "a loop-free intersection was reported");
#endif

    CheckRayQueryTraversal(name, program, false);
    CheckRayQueryTraversal("RayQueryTraversal wave64", RayQueryTraversalProgram64(), true);
    CheckRayQueryTraversalTrinity();
  }

  // Builds a wave32 Format 10 Trinity BVH8 traversal compute shader using image_bvh8_intersect_ray
  // and ds_bvh_stack_rtn_b32. s[0:3] is the output buffer ({t, u, v, tri_node, inst_node, iters}
  // at 32 * lane), s[4:5] is {u64 tlas_hdr, u64 rays}. Closest-hit mode enables ray-level
  // cull_back (0x4000000 in enc_hi) and tightens extent; terminate-on-first-hit uses constant
  // extent 100.0 and clears a U1 alive mask on the first accepted hit. Non-opaque hits (u < 0)
  // require |u| >= 0.25.
  static std::vector<u32> TrinityTraversalProgram(bool terminate_on_first_hit) {
    std::vector<u32> c;
    const auto emit = [&](std::initializer_list<u32> words) { c.insert(c.end(), words); };
    const auto patch_branch = [&](size_t at, size_t target) {
      const auto delta = static_cast<int32_t>(target) - static_cast<int32_t>(at) - 1;
      c[at] = (c[at] & 0xffff0000u) | (static_cast<u32>(delta) & 0xffffu);
    };

    // Load {tlas_hdr, rays} from s[4:5], then nbo (+0x20) and root (+0xc4) from tlas_hdr.
    emit({0xf4080802u, 0xfa000000u}); // s_load_dwordx4 s[32:35], s[4:5], 0x0
    emit({0xbf8cc07fu});              // s_waitcnt lgkmcnt(0)
    emit({0xbe820320u, 0xbe830321u}); // s_mov_b32 s2, s32; s_mov_b32 s3, s33
    emit({0xf4040201u, 0xfa000020u}); // s_load_dwordx2 s[8:9], s[2:3], 0x20 (nbo)
    emit({0xf4000281u, 0xfa0000c4u}); // s_load_dword s10, s[2:3], 0xc4 (tlas root)
    // Load lane ray into v[50:56] from rays + 32 * v0.
    emit({0x34020085u});                         // v_lshlrev_b32 v1, 5, v0
    emit({0x7e060223u});                         // v_mov_b32 v3, s35
    emit({0xd70f6a02u, 0x02020222u});            // v_add_co_u32 v2, vcc_lo, s34, v1
    emit({0x50060680u});                         // v_add_co_ci_u32 v3, vcc_lo, 0, v3, vcc_lo
    emit({0xdc388000u, 0x327d0002u});            // global_load_dwordx4 v[50:53], v[2:3], off
    emit({0xdc388010u, 0x367d0002u});            // global_load_dwordx4 v[54:57], v[2:3], off offset:16
    emit({0xbf8c0070u});                         // s_waitcnt vmcnt(0) lgkmcnt(0)
    // tlas_node_base = tlas_hdr + nbo; encoded_tlas = tlas_node_base >> 3 in v[2:3].
    emit({0x80060802u, 0x82070903u});            // s_add_u32 s6, s2, s8; s_addc_u32 s7, s3, s9
    emit({0x7e040206u, 0x7e060207u});            // v_mov_b32 v2, s6; v_mov_b32 v3, s7
    emit({0xd7000002u, 0x02020483u});            // v_lshrrev_b64 v[2:3], 3, v[2:3]
    if (!terminate_on_first_hit) {
      emit({0x380606ffu, 0x04000000u});          // v_or_b32 v3, 0x4000000, v3 (cull_back)
    }
    // Trinity BVH8 T# in s[12:15]: base 0, sorted, max size, bary+pointer_flags+inst+compressed.
    AppendSMovLiteral(&c, 12, 0u);
    AppendSMovLiteral(&c, 13, 0x80000000u);
    AppendSMovLiteral(&c, 14, 0xffffffffu);
    AppendSMovLiteral(&c, 15, 0x81f003ffu);
    emit({0xbe90037eu});                         // s_mov_b32 s16, exec_lo
    if (terminate_on_first_hit) {
      emit({0xbe91037eu});                       // s_mov_b32 s17, exec_lo (alive mask)
    }
    // Initialize traversal state: v[4:5]=enc, v6=extent, v7=mask, v[8:13]=ray, v14=node.
    emit({0x7e080302u, 0x7e0a0303u});            // v_mov_b32 v4, v2; v_mov_b32 v5, v3
    if (terminate_on_first_hit) {
      AppendVMovLiteral(&c, 6, std::bit_cast<u32>(100.0f));
    } else {
      emit({0x7e0c0335u});                       // v_mov_b32 v6, v53 (ray t_max)
    }
    AppendVMovLiteral(&c, 7, 0xffu);             // v7 = cull_mask
    emit({0x7e100332u, 0x7e120333u, 0x7e140334u}); // v[8:10] = origin v[50:52]
    emit({0x7e160336u, 0x7e180337u, 0x7e1a0338u}); // v[11:13] = dir v[54:56]
    emit({0x7e1c020au});                         // v_mov_b32 v14, s10 (tlas root)
    emit({0x341e008fu});                         // v_lshlrev_b32 v15, 15, v0 (stack ctrl)
    AppendVMovLiteral(&c, 16, 0xffffffffu);      // v16 = inst_node
    AppendVMovU32(&c, 17, 0u);                   // v17 = best_u
    AppendVMovU32(&c, 18, 0u);                   // v18 = best_v
    AppendVMovLiteral(&c, 19, 0xffffffffu);      // v19 = best_tri
    AppendVMovLiteral(&c, 20, 0xffffffffu);      // v20 = best_inst
    AppendVMovU32(&c, 21, 0u);                   // v21 = iterations
    emit({0x7e2c0306u});                         // v_mov_b32 v22, v6 (best_t)
    AppendVMovLiteral(&c, 23, 0xffffffffu);      // v23 = stack walkback sentinel (-1)

    const size_t loop_pc = c.size();
    emit({0x4a2a2a81u});                         // v_add_nc_u32 v21, 1, v21
    emit({0x363c1c87u});                         // v_and_b32 v30, 7, v14 (kind = node & 7)
    // image_bvh8_intersect_ray v[32:41], v[4:14], s[12:15] (r128=1, dmask=0xf, nsa=0)
    emit({EncodeMimg0(0xe5, 15, 0, false, 0, true), EncodeMimg1(32, 4, 3)});
    emit({0xbf8c3f70u});                         // s_waitcnt vmcnt(0)

    // Triangle handler: if (kind <= 1)
    emit({0x7d8c3c81u});                         // v_cmp_ge_u32 vcc_lo, 1, v30 (1 >= kind)
    emit({0xbe943c6au});                         // s_and_saveexec_b32 s20, vcc_lo
    const size_t br_after_tri = c.size();
    emit({EncodeSopp(0x08, 0)});                 // s_cbranch_execz after_tri
    const auto test_slot = [&](u32 slot, u32 tnum, u32 tden, u32 uv_u, u32 uv_v) {
      emit({EncodeVop1(0x2a, 24, 256 + tden)});          // v_rcp_f32 v24, tden
      emit({EncodeVop2(0x08, 25, 256 + tnum, 24)});      // v_mul_f32 v25, tnum, v24 (t)
      emit({EncodeVopc(0x04, 256 + 6, 25)});             // v_cmp_gt_f32 vcc_lo, v6, v25 (extent > t)
      // Non-opaque if sign bit of uv_u is set (uv_u < 0 signed).
      AppendVop3(&c, 0x081, 22, 256 + uv_u, InlineU32(0), 0); // v_cmp_lt_i32 s22, uv_u, 0
      emit({EncodeVop2(0x1b, 24, 255, 24), 0x7fffffffu});     // v_and_b32 v24, 0x7fffffff, |rcp(tden)|
      emit({EncodeVop2(0x1b, 26, 255, uv_u), 0x7fffffffu});   // v_and_b32 v26, 0x7fffffff, |u_num|
      emit({EncodeVop2(0x1b, 27, 255, uv_v), 0x7fffffffu});   // v_and_b32 v27, 0x7fffffff, |v_num|
      emit({EncodeVop2(0x08, 26, 256 + 26, 24)});             // v_mul_f32 v26, |u_num|, |rcp(tden)|
      emit({EncodeVop2(0x08, 27, 256 + 27, 24)});             // v_mul_f32 v27, |v_num|, |rcp(tden)|
      // Alpha test: |u| >= 0.25f (0x3e800000).
      AppendVMovLiteral(&c, 28, 0x3e800000u);
      AppendVop3(&c, 0x003, 23, 256 + 28, 256 + 26, 0);  // v_cmp_le_f32 s23, 0.25f, |u|
      emit({EncodeSop2(0x14, 24, 22, 23)});              // s_andn2_b32 s24, s22, s23 (rejected)
      emit({EncodeSop2(0x14, 106, 106, 24)});            // s_andn2_b32 vcc_lo, vcc_lo, s24
      emit({EncodeSop1(0x3c, 25, 106)});                 // s_and_saveexec_b32 s25, vcc_lo
      if (terminate_on_first_hit) {
        emit({EncodeSop2(0x14, 17, 17, 126)});           // s_andn2_b32 s17, s17, exec_lo
      } else {
        emit({EncodeVop1(0x01, 6, 256 + 25)});           // v_mov_b32 v6, v25 (extent = t)
      }
      emit({EncodeVop1(0x01, 22, 256 + 25)});            // v_mov_b32 v22, v25 (best_t)
      emit({EncodeVop1(0x01, 17, 256 + 26)});            // v_mov_b32 v17, v26 (best_u)
      emit({EncodeVop1(0x01, 18, 256 + 27)});            // v_mov_b32 v18, v27 (best_v)
      emit({EncodeVop2(0x1b, 19, 255, 14), 0xfffffffeu}); // v_and_b32 v19, ~1, v14
      if (slot == 1u) {
        emit({EncodeVop2(0x1c, 19, InlineU32(1), 19)});  // v_or_b32 v19, 1, v19
      }
      emit({EncodeVop1(0x01, 20, 256 + 16)});            // v_mov_b32 v20, v16 (best_inst)
      emit({EncodeSop1(0x04, 126, 25)});                 // s_mov_b32 exec_lo, s25
    };
    test_slot(0u, 32, 33, 34, 35);
    test_slot(1u, 36, 37, 38, 39);
    // Triangle chaining from v40 (shape): delta = (v40 >> 24) & 0xf9.
    emit({EncodeVop2(0x18, 24, InlineU32(24), 40)});     // v_lshrrev_b32 v24, 24, v40
    emit({EncodeVop2(0x1b, 24, 255, 24), 0xf9u});        // v_and_b32 v24, 0xf9, v24
    emit({EncodeVop2(0x1b, 25, 255, 14), 0xfffffffeu});  // v_and_b32 v25, ~1, v14
    emit({EncodeVop2(0x25, 25, 256 + 25, 24)});          // v_add_nc_u32 v25, v25, v24
    emit({EncodeVopc(0xc5, InlineU32(0), 24)});          // v_cmp_ne_u32 vcc_lo, 0, v24
    AppendVMovLiteral(&c, 38, 0xfffffff9u);              // v38 = stop marker
    AppendVMovLiteral(&c, 39, 0xffffffffu);              // v39 = -1 (no chain)
    emit({EncodeSop1(0x3c, 25, 106)});                   // s_and_saveexec_b32 s25, vcc_lo
    emit({EncodeVop1(0x01, 39, 256 + 25)});              // v_mov_b32 v39, v25 (chained tri)
    emit({EncodeSop1(0x04, 126, 25)});                   // s_mov_b32 exec_lo, s25
    patch_branch(br_after_tri, c.size());
    emit({0xbefe0314u});                                 // s_mov_b32 exec_lo, s20

    // Instance handler: if (kind == 6)
    emit({EncodeVopc(0xc2, InlineU32(6), 30)});          // v_cmp_eq_u32 vcc_lo, 6, v30
    emit({0xbe943c6au});                                 // s_and_saveexec_b32 s20, vcc_lo
    const size_t br_after_inst = c.size();
    emit({EncodeSopp(0x08, 0)});                         // s_cbranch_execz after_inst
    emit({EncodeVop1(0x01, 4, 256 + 34)});               // v_mov_b32 v4, v34 (blas_enc_lo)
    emit({EncodeVop1(0x01, 5, 256 + 35)});               // v_mov_b32 v5, v35 (blas_enc_hi)
    emit({EncodeVop1(0x01, 16, 256 + 14)});              // v_mov_b32 v16, v14 (inst_node)
    AppendVMovLiteral(&c, 38, 0xfffffff9u);              // v38 = stop marker (push only v39=root)
    patch_branch(br_after_inst, c.size());
    emit({0xbefe0314u});                                 // s_mov_b32 exec_lo, s20

    // ds_bvh_stack_rtn_b32 v14, v15, v23, v[32:39] offset:16
    emit({EncodeDs0(0xe1, 16), EncodeDs1Ex(14, 32, 23, 15)});
    emit({0xbf8cc07fu});                                 // s_waitcnt lgkmcnt(0)

    // If bit 31 of stack_ctrl (v15 < 0 signed) is set, return from BLAS to TLAS.
    emit({EncodeVopc(0x84, InlineU32(0), 15)});          // v_cmp_gt_i32 vcc_lo, 0, v15 (0 > v15 => v15 < 0)
    emit({0xbe943c6au});                                 // s_and_saveexec_b32 s20, vcc_lo
    emit({0x7e080302u, 0x7e0a0303u});                    // v4 = tlas_enc_lo; v5 = tlas_enc_hi
    emit({0x7e100332u, 0x7e120333u, 0x7e140334u});       // v[8:10] = world origin
    emit({0x7e160336u, 0x7e180337u, 0x7e1a0338u});       // v[11:13] = world dir
    emit({0xbefe0314u});                                 // s_mov_b32 exec_lo, s20

    // Exit lanes with next_node == 0xfffffffe (or !alive in terminate-on-first-hit mode).
    AppendVMovLiteral(&c, 24, 0xfffffffeu);
    emit({EncodeVopc(0xc5, 256 + 24, 14)});              // v_cmp_ne_u32 vcc_lo, 0xfffffffe, v14
    emit({EncodeSop2(0x0e, 126, 126, 106)});             // s_and_b32 exec_lo, exec_lo, vcc_lo
    if (terminate_on_first_hit) {
      emit({EncodeSop2(0x0e, 126, 126, 17)});            // s_and_b32 exec_lo, exec_lo, s17
    }
    const size_t br_loop = c.size();
    emit({EncodeSopp(0x09, 0)});                         // s_cbranch_execnz loop
    patch_branch(br_loop, loop_pc);

    // Restore exec and store {best_t, best_u, best_v, best_tri, best_inst, iterations}.
    emit({0xbefe0310u});                                 // s_mov_b32 exec_lo, s16
    emit({0x7e500316u, 0x7e520311u, 0x7e540312u, 0x7e560313u}); // v[40:43] = {best_t, u, v, tri}
    emit({0x7e580314u, 0x7e5a0315u});                           // v[44:45] = {inst, iters}
    emit({0xe0781000u, 0x80002801u}); // buffer_store_dwordx4 v[40:43], v1, s[0:3], 0 offen
    emit({0xe0741010u, 0x80002c01u}); // buffer_store_dwordx2 v[44:45], v1, s[0:3], 0 offen offset:16
    emit({0xbf810000u});              // s_endpgm
    return c;
  }

  void CheckRayQueryTraversalTrinity() {
    static constexpr ShaderProfile profile{.maintenance8 = true, .ray_query = true};
    static constexpr ShaderProfile profile_skip_aabbs{
        .maintenance8 = true, .ray_query = true, .ray_traversal_primitive_culling = true};
    const auto compile_program = [&](std::span<const u32> code, ShaderType stage,
                                     const ShaderProfile &use_profile) {
      ShaderComputeInputInfo compute{};
      compute.wave_size = 32;
      compute.host_subgroup_size = 32;
      compute.threads_num[0] = 8;
      compute.threads_num[1] = compute.threads_num[2] = 1;
      compute.thread_ids_num = 1;
      compute.lds_size_dwords = 32 * 16;
      ShaderPixelInputInfo pixel{};
      const std::array<u32, 64> user_data{};
      ShaderRecompiler::CompileOptions options;
      options.stage = stage;
      options.wave_size = 32;
      options.profile = &use_profile;
      options.user_data = user_data;
      if (stage == ShaderType::Compute) {
        options.input_info.compute = &compute;
      } else {
        options.input_info.pixel = &pixel;
      }
      auto translated = ShaderRecompiler::TranslateProgram(code, options);
      ShaderRecompiler::IR::ResourceSpecialization specialization;
      specialization.buffers.resize(translated.program.info.buffers.size());
      auto compiled = ShaderRecompiler::CompileProgram(std::move(translated), options, specialization);
      if (stage == ShaderType::Compute) {
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
        std::string diag;
        tools.SetMessageConsumer([&](spv_message_level_t, const char *, const spv_position_t &,
                                     const char *msg) { diag += std::string(msg) + "\n"; });
        if (!tools.Validate(compiled.spirv)) {
          std::printf("[gpu]     Trinity SPIR-V validation failed:\n%s\n", diag.c_str());
          Require("RayQueryTraversalTrinity", "spirv-val", false, "invalid Trinity ray-query SPIR-V");
        }
      }
      return compiled;
    };
    const auto verify_ray_flags = [&](const char *step, const std::vector<u32> &spirv,
                                      bool expect_cap, u32 expected_flags) {
      bool has_cap = false;
      std::unordered_map<u32, u32> u32_consts;
      std::vector<u32> rq_flags_ids;
      for (size_t i = 5; i < spirv.size();) {
        const u32 wc = spirv[i] >> 16;
        const u32 op = spirv[i] & 0xffffu;
        if (wc == 0 || i + wc > spirv.size()) {
          break;
        }
        if (op == static_cast<u32>(spv::OpCapability) && wc >= 2 &&
            spirv[i + 1] == static_cast<u32>(spv::CapabilityRayTraversalPrimitiveCullingKHR)) {
          has_cap = true;
        } else if (op == static_cast<u32>(spv::OpConstant) && wc == 4) {
          u32_consts[spirv[i + 2]] = spirv[i + 3];
        } else if (op == static_cast<u32>(spv::OpRayQueryInitializeKHR) && wc >= 4) {
          rq_flags_ids.push_back(spirv[i + 3]);
        }
        i += wc;
      }
      Require("RayQueryTraversalTrinity", step, has_cap == expect_cap,
              "RayTraversalPrimitiveCullingKHR capability mismatch");
      Require("RayQueryTraversalTrinity", step, !rq_flags_ids.empty(),
              "missing OpRayQueryInitializeKHR in compiled SPIR-V");
      for (const u32 id : rq_flags_ids) {
        const auto it = u32_consts.find(id);
        Require("RayQueryTraversalTrinity", step,
                it != u32_consts.end() && it->second == expected_flags,
                "OpRayQueryInitializeKHR did not receive expected constant RayFlags");
      }
    };
    const auto closest = TrinityTraversalProgram(false);
    const auto any_hit = TrinityTraversalProgram(true);
    const auto c_closest = compile_program(closest, ShaderType::Compute, profile);
    const auto c_any = compile_program(any_hit, ShaderType::Compute, profile);
    const auto c_closest_skip = compile_program(closest, ShaderType::Compute, profile_skip_aabbs);
    const auto c_any_skip = compile_program(any_hit, ShaderType::Compute, profile_skip_aabbs);
    const auto ci_pixel = compile_program(closest, ShaderType::Pixel, profile).program.info;
    const auto &ci_closest = c_closest.program.info;
    const auto &ci_any = c_any.program.info;
    Require("RayQueryTraversalTrinity", "closest-hit match",
            ci_closest.ray_query && ci_closest.ray_query_tlas == std::array{0u, 1u},
            "closest-hit Trinity BVH8 loop was not rewritten to hardware ray query");
    Require("RayQueryTraversalTrinity", "terminate-first match",
            ci_any.ray_query && ci_any.ray_query_tlas == std::array{0u, 1u},
            "terminate-on-first-hit Trinity BVH8 loop was not rewritten to hardware ray query");
    Require("RayQueryTraversalTrinity", "pixel rejected", !ci_pixel.ray_query,
            "pixel shader Trinity BVH8 traversal should not use ray query");
    verify_ray_flags("closest-flags-default", c_closest.spirv, false, 0x10u);
    verify_ray_flags("any-hit-flags-default", c_any.spirv, false, 0x4u);
    verify_ray_flags("closest-flags-skip-aabbs", c_closest_skip.spirv, true, 0x210u);
    verify_ray_flags("any-hit-flags-skip-aabbs", c_any_skip.spirv, true, 0x204u);

    const auto run_case = [&](const char *name, const std::vector<u32> &program,
                              bool terminate_on_first_hit) {
      using T = TrinityBvh;
      constexpr auto page = BufferCache::CACHING_PAGESIZE;
      constexpr u32 Miss = ~0u;
      constexpr u32 lanes = 8;
      EnsureRuntimeContext();
      int64_t direct = -1;
      void *mapped = nullptr;
      bool allocated =
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), 4 * page, page, 0, &direct) == 0;
      if (allocated) {
        allocated =
            LibKernel::Memory::KernelMapDirectMemory(&mapped, 4 * page, 0x3, 0, direct, page) == 0;
      }
      Require(name, "allocation", allocated, "guest allocation failed");
      const auto blas = reinterpret_cast<uint64_t>(mapped);
      const auto blas_base = blas + T::NodeOffset;
      const auto tlas = blas + page, table = tlas + page, output = table + page;
      auto *words = static_cast<u32 *>(mapped);
      std::fill_n(words, 4 * page / sizeof(u32), 0u);
      WriteTrinityTestBlas({words});
      const T top{words + page / sizeof(u32)};
      constexpr std::array<float, 6> empty_b{0, 0, 0, 0, 0, 0};
      constexpr std::array<float, 12> id{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
      constexpr std::array<float, 12> o2w1{2, 0, 0, 10, 0, 1, 0, 0, 0, 0, 1, 1};
      constexpr std::array<float, 12> w2o1{0.5f, 0, 0, -5, 0, 1, 0, 0, 0, 0, 1, -1};
      constexpr std::array<float, 12> o2w3{1, 0, 0, 17, 0, 1, 0, 2.2f, 0, 0, 1, 4};
      constexpr std::array<float, 12> w2o3{1, 0, 0, -17, 0, 1, 0, -2.2f, 0, 0, 1, -4};
      top.Header(0x020c0024u, 10u, T::Link(0, 3));
      top.CompressedBlock(0, 2, {6u, 6u, 6u, 6u},
                          {{{0, 0, 4.5f, 3, 1, 5.5f},
                            {16, 0, 5.5f, 20, 4, 6.5f},
                            {3, 0, 4.5f, 5, 4, 5.5f},
                            {17, 2.2f, 8.5f, 20, 3.2f, 9.5f}}});
      top.CompressedBlock(1, 0, {T::Empty, T::Empty, T::Empty, T::Empty},
                          {{empty_b, empty_b, empty_b, empty_b}});
      top.Instance(2, blas_base, T::Link(2, 4), 0u, 0xffu, id, id, 0x10);     // inst_node=22
      top.Instance(4, blas_base, T::Link(3, 5), 4u, 0xffu, w2o1, o2w1, 0x11); // inst_node=38, cull-disable
      top.Instance(6, blas_base, T::Link(3, 5), 0u, 0xffu, id, id, 0x12);     // inst_node=54, back-face
      top.Instance(8, blas_base, T::Link(2, 4), 0u, 0xffu, w2o3, o2w3, 0x13); // inst_node=70, behind inst 1

      struct Lane {
        std::array<float, 3> origin;
        float t_max = 100.0f;
        std::array<float, 3> direction{0, 0, 1};
        float t = 100.0f, u = 0, v = 0;
        u32 tri = Miss, inst = Miss;
      };
      constexpr auto NaN = std::numeric_limits<float>::quiet_NaN();
      const std::array<Lane, 8> cases{{
          {{0.2f, 0.3f, 0}, 100, {0, 0, 1}, 5, 0.3f, 0.2f, 40, 22},   // Opaque slot 0
          {{0.9f, 0.6f, 0}, 100, {0, 0, 1}, 5, 0.5f, 0.4f, 41, 22},   // Non-opaque slot 1 alpha-pass
          {{2.2f, 0.3f, 0}, 100, {0, 0, 1}, 5, 0.3f, 0.2f, 48, 22},   // Chained opaque
          {{16.8f, 0.6f, 0}, 100, {0, 0, 1}, 6, 0.2f, 0.3f, 56, 38},  // Back-face + inst_flags=4
          terminate_on_first_hit
              ? Lane{{3.4f, 0.6f, 0}, 100, {0, 0, 1}, 5, 0.2f, 0.3f, 56, 54}  // Double-sided hit
              : Lane{{3.4f, 0.6f, 0}, 100, {0, 0, 1}, 100, 0, 0, Miss, Miss}, // Back-face culled
          {{17.2f, 2.4f, 0}, 100, {0, 0, 1}, 9, 0.2f, 0.2f, 40, 70},  // Non-opaque alpha-reject -> inst 3
          terminate_on_first_hit
              ? Lane{{10.0f, 10.0f, 0}, 100, {0, 0, 1}, 100, 0, 0, Miss, Miss} // Miss
              : Lane{{0.2f, 0.3f, 0}, 4, {0, 0, 1}, 4, 0, 0, Miss, Miss},      // t_max clip
          {{0.2f, 0.3f, 0}, 100, {0, 0, NaN}, 100, 0, 0, Miss, Miss},          // NaN ray
      }};
      u32 *inputs = words + 2 * page / sizeof(u32);
      const auto rays = table + 0x100;
      inputs[0] = static_cast<u32>(tlas);
      inputs[1] = static_cast<u32>(tlas >> 32);
      inputs[2] = static_cast<u32>(rays);
      inputs[3] = static_cast<u32>(rays >> 32);
      for (u32 i = 0; i < lanes; ++i) {
        const auto &lane = cases[i];
        const std::array<float, 7> ray{lane.origin[0],   lane.origin[1],    lane.origin[2],
                                       lane.t_max,       lane.direction[0], lane.direction[1],
                                       lane.direction[2]};
        for (u32 k = 0; k < ray.size(); ++k) {
          inputs[0x40 + 8 * i + k] = std::bit_cast<u32>(ray[k]);
        }
      }
      ShaderMapUserData(reinterpret_cast<uint64_t>(program.data()),
                        {.type = Prospero::ShaderBinaryType::kCs,
                         .code_size_bytes = static_cast<uint32_t>(program.size() * sizeof(u32))});

      m_runtime_context.ray_query_enabled = true;
      m_runtime_context.ray_traversal_primitive_culling_enabled = m_ray_traversal_primitive_culling;
      RenderContext context(m_runtime_context);
      context.InitializeGpu(nullptr);
      LibKernel::Memory::InstallGpuResources(&context);
      context.GetGpu().SendCommandSync([&] {
        CommandProcessor processor(context, 0);
        processor.BufferInit();
        auto &scheduler = context.GetCommandScheduler();
        auto &cache = context.GetBufferCache();
        auto &shaders = processor.GetShCtx();
        context.MapMemory(blas, 4 * page);
        (void)cache.ObtainBuffer(blas, 3 * page, false);
        shaders.SetCsShader({.data_addr = reinterpret_cast<uint64_t>(program.data()),
                             .num_thread_x = lanes,
                             .num_thread_y = 1,
                             .num_thread_z = 1,
                             .user_sgpr = 6,
                             .lds_size = 4});
        ShaderBufferResource descriptor{};
        descriptor.UpdateAddress48(output);
        descriptor.fields[2] = lanes * 32;
        descriptor.fields[3] =
            DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u);
        for (u32 i = 0; i < 4; ++i) {
          shaders.SetCsUserSgpr(i, descriptor.fields[i]);
        }
        shaders.SetCsUserSgpr(4, static_cast<u32>(table));
        shaders.SetCsUserSgpr(5, static_cast<u32>(table >> 32));
        const auto dispatch = [&] {
          const u32 wave32 = 1u << Pm4::COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_SHIFT;
          processor.DispatchDirect(1, 1, 1, 0x41u | wave32);
          scheduler.Finish();
          cache.ProcessFaultBuffer();
          cache.ReadMemory(output, lanes * 32);
          std::vector<u32> result(lanes * 8);
          Require(name, "readback",
                  LibKernel::Memory::TryReadBacking(output, result.data(), lanes * 32),
                  "Trinity traversal output readback failed");
          return result;
        };
        const auto expect = [&](const char *step, const std::vector<u32> &result) {
          const auto close_to = [](u32 value, float wanted) {
            return std::abs(std::bit_cast<float>(value) - wanted) < 1e-4f;
          };
          for (u32 i = 0; i < lanes; ++i) {
            const u32 *hit = result.data() + 8 * i;
            const auto &lane = cases[i];
            const bool ok = close_to(hit[0], lane.t) && close_to(hit[1], lane.u) &&
                            close_to(hit[2], lane.v) && hit[3] == lane.tri && hit[4] == lane.inst;
            if (!ok) {
              std::printf("[gpu]     %s ray %u: t %f u %f v %f tri %u inst %u iters %u\n", step, i,
                          std::bit_cast<float>(hit[0]), std::bit_cast<float>(hit[1]),
                          std::bit_cast<float>(hit[2]), hit[3], hit[4], hit[5]);
            }
            Require(name, step, ok, "a Trinity ray found the wrong hit");
          }
        };
        const auto walked = dispatch();
        expect("guest walk", walked);
        const auto queried = [&](const std::vector<u32> &result) {
          // Ray 0 hits box -> inst -> box -> tri in >= 4 software iterations, vs 1 in ray query.
          return result[5] < walked[5] && result[8 * 2 + 5] < walked[8 * 2 + 5];
        };
        auto result = dispatch();
        for (u32 call = 0; call < 8 && !queried(result); ++call) {
          expect("guest walk", result);
          result = dispatch();
        }
        Require(name, "ray query", queried(result), "Trinity loop never traced the host mirror");
        expect("ray query", result);
        result = dispatch();
        Require(name, "ray query", queried(result), "Trinity loop stopped tracing the host mirror");
        expect("ray query", result);
        context.UnmapMemory(blas, 4 * page);
        scheduler.Finish();
      });
      LibKernel::Memory::InstallGpuResources(nullptr);
      context.ShutdownGpu();
      m_runtime_context.ray_query_enabled = false;
      m_runtime_context.ray_traversal_primitive_culling_enabled = false;
      bool released = LibKernel::Memory::KernelMunmap(blas, 4 * page) == 0;
      if (released) {
        released = LibKernel::Memory::KernelReleaseDirectMemory(direct, 4 * page) == 0;
      }
      Require(name, "release", released, "guest allocation release failed");
      std::printf("[gpu]     %-32s ok\n", name);
    };

    run_case("RayQueryTraversal Trinity closest", closest, false);
    run_case("RayQueryTraversal Trinity any-hit", any_hit, true);
  }

  // A traversal over the fan BLAS and a TLAS root box over four instances: A; B scaled, moved and
  // non-opaque; A in front of them with a mask the ray excludes; and A moved behind B. Lane i
  // traces case (i + i / 32) % 8, so the halves of a wave64 trace different rays. The first
  // dispatch walks the guest BVH; once the mirror is ready, a ray query over it feeds the loop's
  // own any-hit and commit code. Both must find the same hits.
  void CheckRayQueryTraversal(const char *name, const std::vector<u32> &program, bool wave64) {
    using G = GuestBvh;
    constexpr auto page = BufferCache::CACHING_PAGESIZE;
    constexpr u32 Last = 1u << 31, Miss = ~0u;
    const u32 lanes = wave64 ? 64 : 8;
    EnsureRuntimeContext();
    int64_t direct = -1;
    void *mapped = nullptr;
    bool allocated =
        LibKernel::Memory::KernelAllocateDirectMemory(
            0, LibKernel::Memory::KernelGetDirectMemorySize(), 4 * page, page, 0, &direct) == 0;
    if (allocated) {
      allocated =
          LibKernel::Memory::KernelMapDirectMemory(&mapped, 4 * page, 0x3, 0, direct, page) == 0;
    }
    Require(name, "allocation", allocated, "guest allocation failed");
    const auto blas = reinterpret_cast<uint64_t>(mapped);
    const auto tlas = blas + page, table = tlas + page, output = table + page;
    auto *words = static_cast<u32 *>(mapped);
    std::fill_n(words, 4 * page / sizeof(u32), 0u);
    WriteFanBlas({words});
    const G top{words + page / sizeof(u32)};
    top.Header(0x2c, 0x200 + 4 * 128);
    top.Instances(0x200, 4);
    top.Children(4, {G::Link(0, 0), G::Link(1, 0), G::Link(2, 0), G::Link(3, 0)});
    top.Bounds(4, 0, {0, 0, 4.5f, 1, 1, 5.5f});
    top.Bounds(4, 1, {16, 0, 5.5f, 20, 4, 6.5f});
    top.Bounds(4, 2, {0, 0, 2.5f, 1, 1, 3.5f});
    top.Bounds(4, 3, {17, 2.5f, 8.5f, 18, 3.5f, 9.5f});
    // Instance i scales x and moves, with the inverse at +8 and user data 0x100 + i at +112.
    const auto instance = [&](u32 index, u32 root, u32 flags, float scale,
                              std::array<float, 3> move) {
      u32 *record = top.Instance(0x200 + 128 * index, blas, root, flags,
                                 {scale, 0, 0, 0, 1, 0, 0, 0, 1, move[0], move[1], move[2]});
      const std::array<float, 12> inverse{1 / scale,        0,        0,       0, 1, 0, 0, 0, 1,
                                          -move[0] / scale, -move[1], -move[2]};
      for (u32 i = 0; i < inverse.size(); ++i) {
        record[2 + i] = std::bit_cast<u32>(inverse[i]);
      }
      record[112 / 4] = 0x100 + index;
    };
    instance(0, G::Link(6, 5), 0xff01, 1, {0, 0, 0});
    instance(1, G::Link(8, 5), 0xff02, 2, {10, 0, 1});
    instance(2, G::Link(6, 5), 0xfb01, 1, {0, 0, -2});
    instance(3, G::Link(6, 5), 0xff01, 1, {17, 2.5f, 4});

    struct Lane {
      std::array<float, 3> origin;
      float t_max = 100;
      std::array<float, 3> direction{0, 0, 1};
      float t = 100, u = 0, v = 0;
      u32 record = Miss, user = Miss;
    };
    constexpr auto NaN = std::numeric_limits<float>::quiet_NaN();
    constexpr std::array<Lane, 8> cases{{
        {{0.2f, 0.3f, 0}, 100, {0, 0, 1}, 5, 0.3f, 0.5f, 96, 0x100},
        {{0.9f, 0.6f, 0}, 100, {0, 0, 1}, 5, 0.4f, 0.5f, 97 | Last, 0x100},
        {{0.5f, 0.1f, 0}, 100, {0, 0, 1}, 5, 0.1f, 0.4f, 96, 0x100}, // Opaque below u = 0.25.
        {{19, 2.5f, 0}, 100, {0, 0, 1}, 6, 0.625f, 0.25f, 98 | Last, 0x101},
        {{16.4f, 1, 0}, 100, {0, 0, 1}, 6, 0.7f, 0.2f, 99 | Last, 0x101},
        {{17.6f, 2.8f, 0}, 100, {0, 0, 1}, 9, 0.3f, 0.1f, 96, 0x103}, // B at u = 0.2, then A.
        {{0.2f, 0.3f, 0}, 100, {0, 0, NaN}},                          // An invalid ray.
        {{0.2f, 0.3f, 0}, 4, {0, 0, 1}, 4},                           // A is past t_max.
    }};
    u32 *inputs = words + 2 * page / sizeof(u32);
    const auto rays = table + 0x100;
    inputs[0] = static_cast<u32>(tlas);
    inputs[1] = static_cast<u32>(tlas >> 32);
    inputs[2] = static_cast<u32>(rays);
    inputs[3] = static_cast<u32>(rays >> 32);
    for (u32 i = 0; i < lanes; ++i) {
      const auto &lane = cases[(i + i / 32) % cases.size()];
      const std::array<float, 7> ray{lane.origin[0],   lane.origin[1],    lane.origin[2],
                                     lane.t_max,       lane.direction[0], lane.direction[1],
                                     lane.direction[2]};
      for (u32 k = 0; k < ray.size(); ++k) {
        inputs[0x40 + 8 * i + k] = std::bit_cast<u32>(ray[k]);
      }
    }
    ShaderMapUserData(reinterpret_cast<uint64_t>(program.data()),
                      {.type = Prospero::ShaderBinaryType::kCs,
                       .code_size_bytes = static_cast<uint32_t>(program.size() * sizeof(u32))});

    m_runtime_context.ray_query_enabled = true;
    m_runtime_context.ray_traversal_primitive_culling_enabled = m_ray_traversal_primitive_culling;
    RenderContext context(m_runtime_context);
    context.InitializeGpu(nullptr);
    LibKernel::Memory::InstallGpuResources(&context);
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      auto &scheduler = context.GetCommandScheduler();
      auto &cache = context.GetBufferCache();
      auto &shaders = processor.GetShCtx();
      context.MapMemory(blas, 4 * page);
      // Buffers back the BVHs and rays, as a guest's GPU-built ones, so the first walk reads them.
      (void)cache.ObtainBuffer(blas, 3 * page, false);
      shaders.SetCsShader({.data_addr = reinterpret_cast<uint64_t>(program.data()),
                           .num_thread_x = lanes,
                           .num_thread_y = 1,
                           .num_thread_z = 1,
                           .user_sgpr = 6,
                           .lds_size = static_cast<uint16_t>(wave64 ? 8 : 1)});
      ShaderBufferResource descriptor{};
      descriptor.UpdateAddress48(output);
      descriptor.fields[2] = lanes * 32;
      descriptor.fields[3] =
          DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u);
      for (u32 i = 0; i < 4; ++i) {
        shaders.SetCsUserSgpr(i, descriptor.fields[i]);
      }
      shaders.SetCsUserSgpr(4, static_cast<u32>(table));
      shaders.SetCsUserSgpr(5, static_cast<u32>(table >> 32));
      const auto dispatch = [&] {
        const u32 wave32 = wave64 ? 0 : 1u << Pm4::COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_SHIFT;
        processor.DispatchDirect(1, 1, 1, 0x41u | wave32);
        scheduler.Finish();
        // Creates buffers for the pages the mirror faulted on.
        cache.ProcessFaultBuffer();
        cache.ReadMemory(output, lanes * 32);
        std::vector<u32> result(lanes * 8);
        Require(name, "readback",
                LibKernel::Memory::TryReadBacking(output, result.data(), lanes * 32),
                "the traversal output could not be read back");
        return result;
      };
      const auto expect = [&](const char *step, const std::vector<u32> &result) {
        const auto close_to = [](u32 value, float wanted) {
          return std::abs(std::bit_cast<float>(value) - wanted) < 1e-4f;
        };
        for (u32 i = 0; i < lanes; ++i) {
          const u32 *hit = result.data() + 8 * i;
          const auto &lane = cases[(i + i / 32) % cases.size()];
          const bool ok = close_to(hit[0], lane.t) && close_to(hit[1], lane.u) &&
                          close_to(hit[2], lane.v) && hit[3] == lane.record && hit[4] == lane.user;
          if (!ok) {
            std::printf("[gpu]     %s ray %u: t %f u %f v %f record 0x%x user 0x%x\n", step, i,
                        std::bit_cast<float>(hit[0]), std::bit_cast<float>(hit[1]),
                        std::bit_cast<float>(hit[2]), hit[3], hit[4]);
          }
          Require(name, step, ok, "a ray found the wrong hit");
        }
      };
      const auto walked = dispatch();
      expect("guest walk", walked);
      // A query iteration takes one candidate: fewer than the walk, which also visits boxes.
      const auto queried = [&](const std::vector<u32> &result) {
        for (u32 i = 0; i < lanes; ++i) {
          if (result[8 * i + 5] >= walked[8 * i + 5])
            return false;
        }
        return true;
      };
      auto result = dispatch();
      for (u32 call = 0; call < 8 && !queried(result); ++call) {
        expect("guest walk", result);
        result = dispatch();
      }
      Require(name, "ray query", queried(result), "the loop never traced the mirror");
      expect("ray query", result);
      result = dispatch();
      Require(name, "ray query", queried(result), "the loop stopped tracing the mirror");
      expect("ray query", result);
      context.UnmapMemory(blas, 4 * page);
      scheduler.Finish();
    });
    LibKernel::Memory::InstallGpuResources(nullptr);
    context.ShutdownGpu();
    m_runtime_context.ray_query_enabled = false;
    m_runtime_context.ray_traversal_primitive_culling_enabled = false;
    bool released = LibKernel::Memory::KernelMunmap(blas, 4 * page) == 0;
    if (released) {
      released = LibKernel::Memory::KernelReleaseDirectMemory(direct, 4 * page) == 0;
    }
    Require(name, "release", released, "guest allocation release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }

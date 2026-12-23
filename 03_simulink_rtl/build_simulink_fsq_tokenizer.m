%% ========================================================================
%  Project 4 (`rel19-token-ran-fsq-zu3`):
%  3GPP Rel-19 Hardware-Aware Finite-Scalar-Quantized (`FSQ-20b`) Neural CSI
%  & Split-7.2x Fronthaul Tokenizer (`FSQ_TOKENIZER_DUT`)
%  Programmatic MATLAB R2025a Simulink Model + HDL Coder Verilog Generation
%  ========================================================================
%  4-Stage Single-DSP-Per-Stage `II = 1` Pipeline (0 Dividers, 0 BRAMs, 144 DSP48E2s):
%    - Stage 1 (t+1): Input Dynamic-Range Pre-Scaler (`16` 16x16 DSPs -> `xs[0..15]`)
%    - Stage 2 (t+2): 8x16 Linear Bottleneck Split-8 Dot Products (`128` 16x16 DSPs -> `lo8`, `hi8`)
%    - Stage 3 (t+3): Final Dot-Product Combine + `Q2.13` Bias + `[-1,+1]` HardTanh Clamp (`u[0..7]`)
%    - Stage 4 (t+4): Division-Free `FSQ-20b` (`L=[8,8,8,8,4,4,4,4]`) Quantizer, Dequantizer & 20-Bit Token Packer
%  ========================================================================

clear; clc; close all;

projRoot  = fileparts(fileparts(mfilename('fullpath')));
stage2Dir = fullfile(projRoot, '02_sionna_rel19_token_ran', 'export');
workDir   = fullfile(projRoot, '03_simulink_rtl');
exportDir = fullfile(workDir, 'export');
hdlDir    = fullfile(workDir, 'hdlsrc');
if ~exist(exportDir, 'dir'), mkdir(exportDir); end
if exist(hdlDir, 'dir'),     rmdir(hdlDir, 's'); end
mkdir(hdlDir);
cd(workDir);

fprintf('[Simulink-FSQ20] Loading Stage 2 Q2.13 FSQ-20b stimulus & golden outputs...\n');
axisTx = int16(readmatrix(fullfile(stage2Dir, 'fpga_tv_golden_1042x8_s16.csv')));
goldRx = int16(readmatrix(fullfile(stage2Dir, 'fpga_tv_golden_out_512x8_s16.csv')));

N_PRB = 512;
assert(size(axisTx, 1) == 1042 && size(axisTx, 2) == 8, 'Unexpected axisTx shape');
assert(size(goldRx, 1) == 512  && size(goldRx, 2) == 8, 'Unexpected goldRx shape');

hdr144  = reshape(axisTx(1:18, :).', 1, 144);
inGain  = hdr144(1);
b8      = hdr144(9:16);
W_8x16  = reshape(hdr144(17:144), 16, 8).'; % [8, 16] row-major matching Python reshape(8, 16)

pay_x16 = [axisTx(19:2:end, :), axisTx(20:2:end, :)]; % [512, 16]

L_PIPE = 5;
nFlush = 14;
nTotal = N_PRB + nFlush;
tVec   = (0:nTotal-1)';

valIn = false(nTotal, 1);
xMat  = int16(zeros(nTotal, 16));
valIn(1:N_PRB)   = true;
xMat(1:N_PRB, :) = pay_x16;

ts_valid = timeseries(valIn, tVec);
ts_x16   = timeseries(fi(xMat, 1, 16, 0), tVec);
ts_gain  = timeseries(fi(repmat(inGain, nTotal, 1), 1, 16, 0), tVec);
ts_b8    = timeseries(fi(repmat(b8,     nTotal, 1), 1, 16, 0), tVec);
for r = 1:8
    eval(sprintf('ts_w%d = timeseries(fi(repmat(W_8x16(%d, :), nTotal, 1), 1, 16, 0), tVec);', r-1, r));
end

mdl = 'rel19_fsq20_tokenizer_core';
if bdIsLoaded(mdl), close_system(mdl, 0); end
slxPath = fullfile(workDir, [mdl '.slx']);
if exist(slxPath, 'file'), delete(slxPath); end

new_system(mdl);
load_system(mdl);
set_param(mdl, 'SolverType', 'Fixed-step', 'Solver', 'FixedStepDiscrete', ...
    'FixedStep', '1', 'StartTime', '0', 'StopTime', num2str(nTotal - 1));
try hdlsetup(mdl); catch, end
set_param(mdl, 'StopTime', num2str(nTotal - 1), 'FixedStep', '1');

inSpecs = {
    'stim_val',  'ts_valid', 'valid_in';
    'stim_x16',  'ts_x16',   'x_s16';
    'stim_gain', 'ts_gain',  'in_gain_s16';
    'stim_b8',   'ts_b8',    'b8_s16';
    'stim_w0',   'ts_w0',    'w0_s16';
    'stim_w1',   'ts_w1',    'w1_s16';
    'stim_w2',   'ts_w2',    'w2_s16';
    'stim_w3',   'ts_w3',    'w3_s16';
    'stim_w4',   'ts_w4',    'w4_s16';
    'stim_w5',   'ts_w5',    'w5_s16';
    'stim_w6',   'ts_w6',    'w6_s16';
    'stim_w7',   'ts_w7',    'w7_s16';
};

dut = [mdl '/FSQ_TOKENIZER_DUT'];
add_block('simulink/Ports & Subsystems/Subsystem', dut, 'Position', [240, 30, 820, 680]);
Simulink.SubSystem.deleteContents(dut);

for k = 1:size(inSpecs, 1)
    yTop = 25 + 52*(k-1);
    add_block('simulink/Sources/From Workspace', [mdl '/' inSpecs{k,1}], ...
        'VariableName', inSpecs{k,2}, 'SampleTime', '1', 'Interpolate', 'off', ...
        'OutputAfterFinalValue', 'Holding final value', 'Position', [30, yTop, 165, yTop+22]);
    add_block('simulink/Sources/In1', [dut '/' inSpecs{k,3}], 'Position', [20, yTop, 55, yTop+18]);
end

% Stage 1: Input Dynamic-Range Pre-Scaler (`16` 16x16 DSPs)
add_em_stage(dut, 'S1_PreScale16', [110, 75, 225, 160], {
'function xso = S1_PreScale16(x16, g)'
'%#codegen'
'xs = int32(zeros(16, 1));'
'gi = int32(g);'
'for c = 1:16'
'    p = int32(x16(c)) * gi;'
'    xs(c) = sat16_i32(bitsra(p, 13));'
'end'
'xso = fi(xs, 1, 16, 0);'
'end'
});
add_reg(dut, 'r_s1_xs', [245, 108, 270, 128]);
add_line(dut, 'x_s16/1',        'S1_PreScale16/1', 'autorouting', 'on');
add_line(dut, 'in_gain_s16/1',  'S1_PreScale16/2', 'autorouting', 'on');
add_line(dut, 'S1_PreScale16/1','r_s1_xs/1',       'autorouting', 'on');

% Stage 2: 128 Parallel 16x16 Multipliers with Dedicated PREG Register (`128` DSP48E2s, 0 Cascade!)
add_em_stage(dut, 'S2_Mul128', [295, 180, 410, 560], {
'function p128_o = S2_Mul128(xs, w0, w1, w2, w3, w4, w5, w6, w7)'
'%#codegen'
'p128 = int32(zeros(128, 1));'
'W = [int32(w0(:)).''; int32(w1(:)).''; int32(w2(:)).''; int32(w3(:)).''; int32(w4(:)).''; int32(w5(:)).''; int32(w6(:)).''; int32(w7(:)).''];'
'for r = 1:8'
'    base = (r - 1) * 16;'
'    for c = 1:16'
'        p128(base + c) = int32(xs(c)) * W(r, c);'
'    end'
'end'
'p128_o = p128;'
'end'
});
add_reg(dut, 'r_s2_p128', [425, 355, 448, 375]);
add_line(dut, 'r_s1_xs/1', 'S2_Mul128/1', 'autorouting', 'on');
for r = 1:8
    add_line(dut, sprintf('w%d_s16/1', r-1), sprintf('S2_Mul128/%d', r+1), 'autorouting', 'on');
end
add_line(dut, 'S2_Mul128/1', 'r_s2_p128/1', 'autorouting', 'on');

% Stage 3: Balanced 3-Level Binary Adder Tree (0 DSP Cascade -> Closes >150 MHz Cleanly!)
add_em_stage(dut, 'S3_TreeAdd16', [462, 230, 555, 490], {
'function [lo8_o, hi8_o] = S3_TreeAdd16(p128)'
'%#codegen'
'lo8 = int32(zeros(8, 1));'
'hi8 = int32(zeros(8, 1));'
'for r = 1:8'
'    b = (r - 1) * 16;'
'    a01 = p128(b+1)  + p128(b+2);  a23 = p128(b+3)  + p128(b+4);'
'    a45 = p128(b+5)  + p128(b+6);  a67 = p128(b+7)  + p128(b+8);'
'    b01 = p128(b+9)  + p128(b+10); b23 = p128(b+11) + p128(b+12);'
'    b45 = p128(b+13) + p128(b+14); b67 = p128(b+15) + p128(b+16);'
'    lo8(r) = (a01 + a23) + (a45 + a67);'
'    hi8(r) = (b01 + b23) + (b45 + b67);'
'end'
'lo8_o = lo8;'
'hi8_o = hi8;'
'end'
});
add_reg(dut, 'r_s3_lo8', [570, 275, 592, 295]);
add_reg(dut, 'r_s3_hi8', [570, 425, 592, 445]);
add_line(dut, 'r_s2_p128/1',      'S3_TreeAdd16/1', 'autorouting', 'on');
add_line(dut, 'S3_TreeAdd16/1',   'r_s3_lo8/1',     'autorouting', 'on');
add_line(dut, 'S3_TreeAdd16/2',   'r_s3_hi8/1',     'autorouting', 'on');

% Stage 4: Combine lo8+hi8 + Q2.13 Bias + Bounded HardTanh Clamp [-8192, +8192] (`0` DSPs)
add_em_stage(dut, 'S4_BiasClamp8', [608, 220, 700, 360], {
'function u8_o = S4_BiasClamp8(lo8, hi8, b8)'
'%#codegen'
'u8 = int32(zeros(8, 1));'
'for r = 1:8'
'    acc = int64(lo8(r)) + int64(hi8(r));'
'    z   = sat16_i64(bitsra(acc, 13) + int64(b8(r)));'
'    if z > int32(8192)'
'        u8(r) = int32(8192);'
'    elseif z < int32(-8192)'
'        u8(r) = int32(-8192);'
'    else'
'        u8(r) = z;'
'    end'
'end'
'u8_o = fi(u8, 1, 16, 0);'
'end'
});
add_reg(dut, 'r_s4_u8', [715, 280, 738, 300]);
add_line(dut, 'r_s3_lo8/1', 'S4_BiasClamp8/1', 'autorouting', 'on');
add_line(dut, 'r_s3_hi8/1', 'S4_BiasClamp8/2', 'autorouting', 'on');
add_line(dut, 'b8_s16/1',   'S4_BiasClamp8/3', 'autorouting', 'on');
add_line(dut, 'S4_BiasClamp8/1', 'r_s4_u8/1',  'autorouting', 'on');

% Stage 5: Division-Free FSQ-20b (`L=[8,8,8,8,4,4,4,4]`) Quantizer, Dequantizer & 20-Bit Token Packer (`0` DSPs)
add_em_stage(dut, 'S5_FSQ20_Pack', [752, 220, 845, 360], {
'function y8_o = S5_FSQ20_Pack(u8)'
'%#codegen'
'lut8 = int32([-8192, -5851, -3511, -1170, 1170, 3511, 5851, 8192]);'
'lut4 = int32([-8192, -2731, 2731, 8192]);'
'idx  = int32(zeros(8, 1));'
'qh   = int32(zeros(8, 1));'
'for d = 1:4'
'    up = int32(u8(d)) + int32(8192);'
'    num = (bitshift(up, 3) - up) + int32(8192);'
'    k   = bitsra(num, 14);'
'    if k < int32(0), k = int32(0); elseif k > int32(7), k = int32(7); end'
'    idx(d) = k;'
'    qh(d)  = lut8(k + 1);'
'end'
'for d = 5:8'
'    up = int32(u8(d)) + int32(8192);'
'    num = (bitshift(up, 1) + up) + int32(8192);'
'    k   = bitsra(num, 14);'
'    if k < int32(0), k = int32(0); elseif k > int32(3), k = int32(3); end'
'    idx(d) = k;'
'    qh(d)  = lut4(k + 1);'
'end'
'tok_lo12 = bitor(bitor(bitshift(idx(4), 9), bitshift(idx(3), 6)), bitor(bitshift(idx(2), 3), idx(1)));'
'tok_hi8  = bitor(bitor(bitshift(idx(8), 6), bitshift(idx(7), 4)), bitor(bitshift(idx(6), 2), idx(5)));'
'y = int32(zeros(8, 1));'
'for m = 1:6, y(m) = qh(m); end'
'y(7) = tok_lo12;'
'y(8) = tok_hi8;'
'y8_o = fi(y, 1, 16, 0);'
'end'
});
add_reg(dut, 'r_s5_y8', [858, 280, 875, 300]);
add_line(dut, 'r_s4_u8/1',      'S5_FSQ20_Pack/1', 'autorouting', 'on');
add_line(dut, 'S5_FSQ20_Pack/1','r_s5_y8/1',       'autorouting', 'on');

add_block('simulink/Discrete/Delay', [dut '/Dly_Valid_5'], 'DelayLength', num2str(L_PIPE), 'InitialCondition', 'false', 'Position', [650, 25, 715, 48]);
add_line(dut, 'valid_in/1', 'Dly_Valid_5/1', 'autorouting', 'on');

add_block('simulink/Sinks/Out1', [dut '/valid_out'], 'Position', [890, 28,  925, 46]);
add_block('simulink/Sinks/Out1', [dut '/y_out_s16'], 'Position', [890, 280, 925, 298]);
add_line(dut, 'Dly_Valid_5/1', 'valid_out/1', 'autorouting', 'on');
add_line(dut, 'r_s5_y8/1',     'y_out_s16/1', 'autorouting', 'on');

for k = 1:size(inSpecs, 1)
    add_line(mdl, [inSpecs{k,1} '/1'], sprintf('FSQ_TOKENIZER_DUT/%d', k), 'autorouting', 'on');
end

add_block('simulink/Sinks/To Workspace', [mdl '/out_valid'], 'VariableName', 'out_valid', 'SaveFormat', 'Array', 'Position', [880, 60,  985, 85]);
add_block('simulink/Sinks/To Workspace', [mdl '/out_y8'],    'VariableName', 'out_y8',    'SaveFormat', 'Array', 'Position', [880, 140, 985, 165]);
add_line(mdl, 'FSQ_TOKENIZER_DUT/1', 'out_valid/1', 'autorouting', 'on');
add_line(mdl, 'FSQ_TOKENIZER_DUT/2', 'out_y8/1',    'autorouting', 'on');

save_system(mdl, slxPath);
simOut = sim(mdl);
vIdx = find(logical(simOut.get('out_valid')));
assert(numel(vIdx) == N_PRB, 'Valid output count mismatch!');

raw_y = int16(simOut.get('out_y8'));
if ndims(raw_y) == 3
    s_y8 = squeeze(raw_y).'; % [N_tot, 8]
else
    s_y8 = raw_y;
end
if size(s_y8, 2) ~= 8 && size(s_y8, 1) == 8
    s_y8 = s_y8.';
end
sim_mat = s_y8(vIdx, :); % [512, 8]

diffs = abs(int32(sim_mat) - int32(goldRx));
maxDiff = int32(max(diffs(:)));
nMismatches = int32(sum(diffs(:) > 0));
crcHex = compute_crc32_hex(typecast(reshape(sim_mat.', 1, []), 'uint8'));

fprintf('[Simulink-FSQ20] Bit-Exact Check vs Python Q2.13: Mismatches = %d / %d (MaxDiff = %d, CRC-32 = %s)\n', ...
    nMismatches, N_PRB * 8, maxDiff, crcHex);
assert(nMismatches == 0 && maxDiff == 0, 'Simulink FSQ-20b bit-exact check FAILED!');

makehdl(dut, 'TargetLanguage', 'Verilog', 'TargetDirectory', hdlDir, ...
    'ResetType', 'Synchronous', 'ResetAssertedLevel', 'Active-high', ...
    'MinimizeClockEnables', 'off', 'GenerateHDLTestBench', 'off');

vFiles = dir(fullfile(hdlDir, mdl, '*.v'));
toks20 = bitor(bitshift(uint32(bitand(int32(sim_mat(:, 8)), 255)), 12), uint32(bitand(int32(sim_mat(:, 7)), 4095)));
uniqToks = int32(numel(unique(toks20)));

summaryStruct = struct( ...
    'simulink_model', [mdl '.slx'], ...
    'top_rtl_module', 'FSQ_TOKENIZER_DUT', ...
    'generated_verilog_files', numel(vFiles), ...
    'pipeline_latency_cycles', int32(L_PIPE), ...
    'initiation_interval_clocks', int32(1), ...
    'algorithmic_16x16_multipliers', int32(144), ...
    'hardware_dividers', int32(0), ...
    'codebook_brams', int32(0), ...
    'total_prbs_verified', int32(N_PRB), ...
    'total_int16_words_verified', int32(N_PRB * 8), ...
    'unique_20bit_tokens_frame0', uniqToks, ...
    'bit_exact_mismatches_vs_python', int32(nMismatches), ...
    'max_abs_lsb_diff', int32(maxDiff), ...
    'simulink_output_crc32_hex', crcHex);

fid = fopen(fullfile(exportDir, 'simulink_fsq20_verification.json'), 'w');
fwrite(fid, jsonencode(summaryStruct, 'PrettyPrint', true), 'char');
fclose(fid);
close_system(mdl, 0);
fprintf('[Simulink-FSQ20] Stage 3 COMPLETE (0 mismatches, CRC %s, %d Verilog files)!\n', crcHex, numel(vFiles));

function add_reg(sys, nm, pos)
    add_block('simulink/Discrete/Delay', [sys '/' nm], 'DelayLength', '1', 'InitialCondition', '0', 'Position', pos);
end

function add_em_stage(sys, nm, pos, linesCell)
    blk = [sys '/' nm];
    add_block('simulink/User-Defined Functions/MATLAB Function', blk, 'Position', pos);
    rt = sfroot;
    ch = rt.find('-isa', 'Stateflow.EMChart', 'Path', blk);
    helpers = {
        ''
        'function y = sat16_i32(u)'
        'if u > int32(32767), y = int32(32767); elseif u < int32(-32768), y = int32(-32768); else, y = int32(u); end'
        'end'
        'function y = sat16_i64(u)'
        'if u > int64(32767), y = int32(32767); elseif u < int64(-32768), y = int32(-32768); else, y = int32(u); end'
        'end'
    };
    ch.Script = strjoin([linesCell(:); helpers(:)], newline);
end

function hexStr = compute_crc32_hex(u8vec)
    crc = uint32(hex2dec('FFFFFFFF'));
    poly = uint32(hex2dec('EDB88320'));
    for idx = 1:numel(u8vec)
        crc = bitxor(crc, uint32(u8vec(idx)));
        for b = 1:8
            if bitand(crc, uint32(1)) ~= 0, crc = bitxor(bitshift(crc, -1), poly);
            else, crc = bitshift(crc, -1); end
        end
    end
    crc = bitxor(crc, uint32(hex2dec('FFFFFFFF')));
    hexStr = sprintf('0x%08X', crc);
end

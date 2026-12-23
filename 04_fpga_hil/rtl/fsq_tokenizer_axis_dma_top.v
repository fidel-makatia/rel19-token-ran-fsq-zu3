`timescale 1ns / 1ps
// =============================================================================
// Module : fsq_tokenizer_axis_dma_top
// Project: `rel19-token-ran-fsq-zu3` (`3GPP Rel-19 Token-RAN FSQ-20b`)
//          Division-Free, Zero-BRAM Finite-Scalar-Quantized (`FSQ-20b`) Neural
//          CSI & Split-7.2x Fronthaul Tokenizer (`FSQ_TOKENIZER_DUT`, `II = 1`)
// Target : Real Digital AUP-ZU3 (AMD Zynq UltraScale+ XCZU3EG-2SFVC784E)
// =============================================================================

module fsq_tokenizer_axis_dma_top #(
    parameter integer C_S_AXI_ADDR_WIDTH = 7,
    parameter integer C_S_AXI_DATA_WIDTH = 32
)(
    input  wire                          aclk,
    input  wire                          aresetn,

    input  wire [127:0]                  s_axis_tdata,
    input  wire [15:0]                   s_axis_tkeep,
    input  wire                          s_axis_tvalid,
    output wire                          s_axis_tready,
    input  wire                          s_axis_tlast,

    output wire [127:0]                  m_axis_tdata,
    output wire [15:0]                   m_axis_tkeep,
    output wire                          m_axis_tvalid,
    input  wire                          m_axis_tready,
    output wire                          m_axis_tlast,

    input  wire [C_S_AXI_ADDR_WIDTH-1:0] S_AXI_AWADDR,
    input  wire                          S_AXI_AWVALID,
    output reg                           S_AXI_AWREADY,
    input  wire [C_S_AXI_DATA_WIDTH-1:0] S_AXI_WDATA,
    input  wire [3:0]                    S_AXI_WSTRB,
    input  wire                          S_AXI_WVALID,
    output reg                           S_AXI_WREADY,
    output wire [1:0]                    S_AXI_BRESP,
    output reg                           S_AXI_BVALID,
    input  wire                          S_AXI_BREADY,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] S_AXI_ARADDR,
    input  wire                          S_AXI_ARVALID,
    output reg                           S_AXI_ARREADY,
    output reg  [C_S_AXI_DATA_WIDTH-1:0] S_AXI_RDATA,
    output wire [1:0]                    S_AXI_RRESP,
    output reg                           S_AXI_RVALID,
    input  wire                          S_AXI_RREADY,

    output wire [3:0]                    pl_led
);

    localparam [31:0] PL_SIGNATURE = 32'h1480_F520;

    assign S_AXI_BRESP  = 2'b00;
    assign S_AXI_RRESP  = 2'b00;
    assign m_axis_tkeep = 16'hFFFF;

    reg [15:0] cfg_out_beats;
    reg        soft_clear_pulse;
    reg [31:0] fsq_poke_reg;
    reg [31:0] fsq_reload_cnt;

    reg [127:0] fifo_mem [0:63];
    reg [5:0]   fifo_wptr;
    reg [5:0]   fifo_rptr;
    reg [6:0]   fifo_count;
    wire        fifo_almost_full = (fifo_count >= 7'd48);

    reg [10:0]  beat_idx;
    reg         pay_half;

    assign s_axis_tready = aresetn && (!fifo_almost_full);
    wire s_fire = s_axis_tvalid && s_axis_tready;
    wire m_fire = m_axis_tvalid && m_axis_tready;

    reg signed [15:0] in_gain_r;
    reg signed [15:0] b8_r  [0:7];
    reg signed [15:0] w_mat [0:7][0:15];
    reg signed [15:0] lo_x8 [0:7];
    reg signed [15:0] dut_x [0:15];
    reg               dut_valid_in_r;

    integer rr, cc;
    wire [2:0] w_row_sel = (beat_idx - 11'd2) >> 1;
    wire       w_hi_sel  = beat_idx[0];

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            beat_idx       <= 11'd0;
            pay_half       <= 1'b0;
            dut_valid_in_r <= 1'b0;
            in_gain_r      <= 16'sd8192;
            for (rr = 0; rr < 8; rr = rr + 1) begin
                b8_r[rr]  <= 16'sd0;
                lo_x8[rr] <= 16'sd0;
                for (cc = 0; cc < 16; cc = cc + 1)
                    w_mat[rr][cc] <= 16'sd0;
            end
            for (cc = 0; cc < 16; cc = cc + 1)
                dut_x[cc] <= 16'sd0;
        end else begin
            dut_valid_in_r <= 1'b0;
            if (s_fire) begin
                if (beat_idx == 11'd0) begin
                    in_gain_r <= $signed(s_axis_tdata[15:0]);
                    beat_idx  <= 11'd1;
                    pay_half  <= 1'b0;
                end else if (beat_idx == 11'd1) begin
                    for (cc = 0; cc < 8; cc = cc + 1)
                        b8_r[cc] <= $signed(s_axis_tdata[cc*16 +: 16]);
                    beat_idx <= 11'd2;
                end else if (beat_idx >= 11'd2 && beat_idx <= 11'd17) begin
                    for (cc = 0; cc < 8; cc = cc + 1)
                        w_mat[w_row_sel][(w_hi_sel ? 8 : 0) + cc] <= $signed(s_axis_tdata[cc*16 +: 16]);
                    beat_idx <= beat_idx + 11'd1;
                    pay_half <= 1'b0;
                end else begin
                    if (!pay_half) begin
                        for (cc = 0; cc < 8; cc = cc + 1)
                            lo_x8[cc] <= $signed(s_axis_tdata[cc*16 +: 16]);
                        pay_half <= 1'b1;
                        if (s_axis_tlast || (beat_idx == 11'd1041))
                            beat_idx <= 11'd0;
                        else
                            beat_idx <= beat_idx + 11'd1;
                    end else begin
                        for (cc = 0; cc < 8; cc = cc + 1) begin
                            dut_x[cc]     <= lo_x8[cc];
                            dut_x[8 + cc] <= $signed(s_axis_tdata[cc*16 +: 16]);
                        end
                        dut_valid_in_r <= 1'b1;
                        pay_half       <= 1'b0;
                        if (s_axis_tlast || (beat_idx == 11'd1041))
                            beat_idx <= 11'd0;
                        else
                            beat_idx <= beat_idx + 11'd1;
                    end
                end
            end
        end
    end

    wire               dut_ce_out;
    wire               dut_valid_out;
    wire signed [15:0] out_y0, out_y1, out_y2, out_y3, out_y4, out_y5, out_y6, out_y7;

    FSQ_TOKENIZER_DUT u_fsq_tok (
        .clk          (aclk),
        .reset        ((!aresetn) || soft_clear_pulse),
        .clk_enable   (1'b1),
        .valid_in     (dut_valid_in_r),
        .x_s16_0      (dut_x[ 0]), .x_s16_1      (dut_x[ 1]), .x_s16_2      (dut_x[ 2]), .x_s16_3      (dut_x[ 3]),
        .x_s16_4      (dut_x[ 4]), .x_s16_5      (dut_x[ 5]), .x_s16_6      (dut_x[ 6]), .x_s16_7      (dut_x[ 7]),
        .x_s16_8      (dut_x[ 8]), .x_s16_9      (dut_x[ 9]), .x_s16_10     (dut_x[10]), .x_s16_11     (dut_x[11]),
        .x_s16_12     (dut_x[12]), .x_s16_13     (dut_x[13]), .x_s16_14     (dut_x[14]), .x_s16_15     (dut_x[15]),
        .in_gain_s16  (in_gain_r),
        .b8_s16_0     (b8_r[0]), .b8_s16_1 (b8_r[1]), .b8_s16_2 (b8_r[2]), .b8_s16_3 (b8_r[3]),
        .b8_s16_4     (b8_r[4]), .b8_s16_5 (b8_r[5]), .b8_s16_6 (b8_r[6]), .b8_s16_7 (b8_r[7]),
        .w0_s16_0 (w_mat[0][ 0]), .w0_s16_1 (w_mat[0][ 1]), .w0_s16_2 (w_mat[0][ 2]), .w0_s16_3 (w_mat[0][ 3]),
        .w0_s16_4 (w_mat[0][ 4]), .w0_s16_5 (w_mat[0][ 5]), .w0_s16_6 (w_mat[0][ 6]), .w0_s16_7 (w_mat[0][ 7]),
        .w0_s16_8 (w_mat[0][ 8]), .w0_s16_9 (w_mat[0][ 9]), .w0_s16_10(w_mat[0][10]), .w0_s16_11(w_mat[0][11]),
        .w0_s16_12(w_mat[0][12]), .w0_s16_13(w_mat[0][13]), .w0_s16_14(w_mat[0][14]), .w0_s16_15(w_mat[0][15]),
        .w1_s16_0 (w_mat[1][ 0]), .w1_s16_1 (w_mat[1][ 1]), .w1_s16_2 (w_mat[1][ 2]), .w1_s16_3 (w_mat[1][ 3]),
        .w1_s16_4 (w_mat[1][ 4]), .w1_s16_5 (w_mat[1][ 5]), .w1_s16_6 (w_mat[1][ 6]), .w1_s16_7 (w_mat[1][ 7]),
        .w1_s16_8 (w_mat[1][ 8]), .w1_s16_9 (w_mat[1][ 9]), .w1_s16_10(w_mat[1][10]), .w1_s16_11(w_mat[1][11]),
        .w1_s16_12(w_mat[1][12]), .w1_s16_13(w_mat[1][13]), .w1_s16_14(w_mat[1][14]), .w1_s16_15(w_mat[1][15]),
        .w2_s16_0 (w_mat[2][ 0]), .w2_s16_1 (w_mat[2][ 1]), .w2_s16_2 (w_mat[2][ 2]), .w2_s16_3 (w_mat[2][ 3]),
        .w2_s16_4 (w_mat[2][ 4]), .w2_s16_5 (w_mat[2][ 5]), .w2_s16_6 (w_mat[2][ 6]), .w2_s16_7 (w_mat[2][ 7]),
        .w2_s16_8 (w_mat[2][ 8]), .w2_s16_9 (w_mat[2][ 9]), .w2_s16_10(w_mat[2][10]), .w2_s16_11(w_mat[2][11]),
        .w2_s16_12(w_mat[2][12]), .w2_s16_13(w_mat[2][13]), .w2_s16_14(w_mat[2][14]), .w2_s16_15(w_mat[2][15]),
        .w3_s16_0 (w_mat[3][ 0]), .w3_s16_1 (w_mat[3][ 1]), .w3_s16_2 (w_mat[3][ 2]), .w3_s16_3 (w_mat[3][ 3]),
        .w3_s16_4 (w_mat[3][ 4]), .w3_s16_5 (w_mat[3][ 5]), .w3_s16_6 (w_mat[3][ 6]), .w3_s16_7 (w_mat[3][ 7]),
        .w3_s16_8 (w_mat[3][ 8]), .w3_s16_9 (w_mat[3][ 9]), .w3_s16_10(w_mat[3][10]), .w3_s16_11(w_mat[3][11]),
        .w3_s16_12(w_mat[3][12]), .w3_s16_13(w_mat[3][13]), .w3_s16_14(w_mat[3][14]), .w3_s16_15(w_mat[3][15]),
        .w4_s16_0 (w_mat[4][ 0]), .w4_s16_1 (w_mat[4][ 1]), .w4_s16_2 (w_mat[4][ 2]), .w4_s16_3 (w_mat[4][ 3]),
        .w4_s16_4 (w_mat[4][ 4]), .w4_s16_5 (w_mat[4][ 5]), .w4_s16_6 (w_mat[4][ 6]), .w4_s16_7 (w_mat[4][ 7]),
        .w4_s16_8 (w_mat[4][ 8]), .w4_s16_9 (w_mat[4][ 9]), .w4_s16_10(w_mat[4][10]), .w4_s16_11(w_mat[4][11]),
        .w4_s16_12(w_mat[4][12]), .w4_s16_13(w_mat[4][13]), .w4_s16_14(w_mat[4][14]), .w4_s16_15(w_mat[4][15]),
        .w5_s16_0 (w_mat[5][ 0]), .w5_s16_1 (w_mat[5][ 1]), .w5_s16_2 (w_mat[5][ 2]), .w5_s16_3 (w_mat[5][ 3]),
        .w5_s16_4 (w_mat[5][ 4]), .w5_s16_5 (w_mat[5][ 5]), .w5_s16_6 (w_mat[5][ 6]), .w5_s16_7 (w_mat[5][ 7]),
        .w5_s16_8 (w_mat[5][ 8]), .w5_s16_9 (w_mat[5][ 9]), .w5_s16_10(w_mat[5][10]), .w5_s16_11(w_mat[5][11]),
        .w5_s16_12(w_mat[5][12]), .w5_s16_13(w_mat[5][13]), .w5_s16_14(w_mat[5][14]), .w5_s16_15(w_mat[5][15]),
        .w6_s16_0 (w_mat[6][ 0]), .w6_s16_1 (w_mat[6][ 1]), .w6_s16_2 (w_mat[6][ 2]), .w6_s16_3 (w_mat[6][ 3]),
        .w6_s16_4 (w_mat[6][ 4]), .w6_s16_5 (w_mat[6][ 5]), .w6_s16_6 (w_mat[6][ 6]), .w6_s16_7 (w_mat[6][ 7]),
        .w6_s16_8 (w_mat[6][ 8]), .w6_s16_9 (w_mat[6][ 9]), .w6_s16_10(w_mat[6][10]), .w6_s16_11(w_mat[6][11]),
        .w6_s16_12(w_mat[6][12]), .w6_s16_13(w_mat[6][13]), .w6_s16_14(w_mat[6][14]), .w6_s16_15(w_mat[6][15]),
        .w7_s16_0 (w_mat[7][ 0]), .w7_s16_1 (w_mat[7][ 1]), .w7_s16_2 (w_mat[7][ 2]), .w7_s16_3 (w_mat[7][ 3]),
        .w7_s16_4 (w_mat[7][ 4]), .w7_s16_5 (w_mat[7][ 5]), .w7_s16_6 (w_mat[7][ 6]), .w7_s16_7 (w_mat[7][ 7]),
        .w7_s16_8 (w_mat[7][ 8]), .w7_s16_9 (w_mat[7][ 9]), .w7_s16_10(w_mat[7][10]), .w7_s16_11(w_mat[7][11]),
        .w7_s16_12(w_mat[7][12]), .w7_s16_13(w_mat[7][13]), .w7_s16_14(w_mat[7][14]), .w7_s16_15(w_mat[7][15]),
        .ce_out       (dut_ce_out),
        .valid_out    (dut_valid_out),
        .y_out_s16_0  (out_y0), .y_out_s16_1 (out_y1), .y_out_s16_2 (out_y2), .y_out_s16_3 (out_y3),
        .y_out_s16_4  (out_y4), .y_out_s16_5 (out_y5), .y_out_s16_6 (out_y6), .y_out_s16_7 (out_y7)
    );

    wire [127:0] out_word128 = {out_y7, out_y6, out_y5, out_y4, out_y3, out_y2, out_y1, out_y0};
    wire [19:0]  cur_tok20   = {out_y7[7:0], out_y6[11:0]};

    reg [15:0] pkt_out_cnt;
    reg [31:0] nonzero_tok_cnt;
    assign m_axis_tvalid = (fifo_count != 7'd0);
    assign m_axis_tdata  = fifo_mem[fifo_rptr];
    assign m_axis_tlast  = m_axis_tvalid && (pkt_out_cnt == (cfg_out_beats - 16'd1));

    wire fifo_push = dut_valid_out && (fifo_count < 7'd64);
    wire fifo_pop  = m_fire;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            fifo_wptr       <= 6'd0;
            fifo_rptr       <= 6'd0;
            fifo_count      <= 7'd0;
            pkt_out_cnt     <= 16'd0;
            nonzero_tok_cnt <= 32'd0;
        end else begin
            if (fifo_push) begin
                fifo_mem[fifo_wptr] <= out_word128;
                fifo_wptr <= fifo_wptr + 6'd1;
                if (cur_tok20 != 20'd0)
                    nonzero_tok_cnt <= nonzero_tok_cnt + 32'd1;
            end
            if (fifo_pop) begin
                fifo_rptr <= fifo_rptr + 6'd1;
                if (pkt_out_cnt == (cfg_out_beats - 16'd1))
                    pkt_out_cnt <= 16'd0;
                else
                    pkt_out_cnt <= pkt_out_cnt + 16'd1;
            end
            case ({fifo_push, fifo_pop})
                2'b10: fifo_count <= fifo_count + 7'd1;
                2'b01: fifo_count <= fifo_count - 7'd1;
                default: fifo_count <= fifo_count;
            endcase
        end
    end

    // Two-cycle 64-bit IEEE 802.3 CRC-32 across 128-bit PRB outputs (outputs spaced >= 2 clocks)
    function [31:0] next_crc32_64b;
        input [31:0] crc_in;
        input [63:0] data_64;
        reg   [31:0] c;
        reg   [7:0]  bv;
        integer      bi, ki;
        begin
            c = crc_in;
            for (bi = 0; bi < 8; bi = bi + 1) begin
                bv = data_64[bi*8 +: 8];
                c = c ^ {24'd0, bv};
                for (ki = 0; ki < 8; ki = ki + 1)
                    c = c[0] ? ((c >> 1) ^ 32'hEDB88320) : (c >> 1);
            end
            next_crc32_64b = c;
        end
    endfunction

    reg [31:0] in_beats_cnt, out_beats_cnt, active_cycles_cnt, crc32_state;
    reg        timer_run, done_sticky;
    reg        crc_lo_v, crc_hi_v;
    reg [63:0] crc_lo_d, crc_hi_d;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            in_beats_cnt      <= 32'd0;
            out_beats_cnt     <= 32'd0;
            active_cycles_cnt <= 32'd0;
            timer_run         <= 1'b0;
            done_sticky       <= 1'b0;
            crc_lo_v          <= 1'b0;
            crc_hi_v          <= 1'b0;
            crc_lo_d          <= 64'd0;
            crc_hi_d          <= 64'd0;
            crc32_state       <= 32'hFFFF_FFFF;
        end else begin
            crc_lo_v <= dut_valid_out;
            if (dut_valid_out) begin
                crc_lo_d <= out_word128[63:0];
                crc_hi_d <= out_word128[127:64];
            end
            if (crc_lo_v) begin
                crc32_state <= next_crc32_64b(crc32_state, crc_lo_d);
                crc_hi_v    <= 1'b1;
            end else if (crc_hi_v) begin
                crc32_state <= next_crc32_64b(crc32_state, crc_hi_d);
                crc_hi_v    <= 1'b0;
            end

            if (s_fire) begin
                in_beats_cnt <= in_beats_cnt + 32'd1;
                if (!timer_run && !done_sticky) begin
                    timer_run         <= 1'b1;
                    active_cycles_cnt <= 32'd1;
                end
            end
            if (timer_run) begin
                if (m_fire && m_axis_tlast) begin
                    timer_run   <= 1'b0;
                    done_sticky <= 1'b1;
                end else if (!(s_fire && (in_beats_cnt == 32'd0))) begin
                    active_cycles_cnt <= active_cycles_cnt + 32'd1;
                end
            end
            if (m_fire)
                out_beats_cnt <= out_beats_cnt + 32'd1;
        end
    end

    wire [31:0] stream_crc32_final = ~crc32_state;

    reg [C_S_AXI_ADDR_WIDTH-1:0] awaddr_lat;
    reg                          aw_got, w_got;
    reg [C_S_AXI_DATA_WIDTH-1:0] wdata_lat;

    always @(posedge aclk) begin
        if (!aresetn) begin
            S_AXI_AWREADY <= 1'b0; S_AXI_WREADY <= 1'b0; S_AXI_BVALID <= 1'b0;
            S_AXI_ARREADY <= 1'b0; S_AXI_RVALID <= 1'b0; S_AXI_RDATA  <= 32'd0;
            aw_got <= 1'b0; w_got <= 1'b0; awaddr_lat <= 7'd0; wdata_lat <= 32'd0;
            soft_clear_pulse <= 1'b0;
            cfg_out_beats    <= 16'd512;
            fsq_poke_reg     <= 32'd0;
            fsq_reload_cnt   <= 32'd0;
        end else begin
            soft_clear_pulse <= 1'b0;
            S_AXI_AWREADY    <= 1'b0;
            S_AXI_WREADY     <= 1'b0;
            if (!aw_got && S_AXI_AWVALID) begin
                aw_got <= 1'b1; awaddr_lat <= S_AXI_AWADDR; S_AXI_AWREADY <= 1'b1;
            end
            if (!w_got && S_AXI_WVALID) begin
                w_got <= 1'b1; wdata_lat <= S_AXI_WDATA; S_AXI_WREADY <= 1'b1;
            end
            if (aw_got && w_got && !S_AXI_BVALID) begin
                S_AXI_BVALID <= 1'b1; aw_got <= 1'b0; w_got <= 1'b0;
                case (awaddr_lat[5:2])
                    4'h0: soft_clear_pulse <= wdata_lat[0];
                    4'h1: cfg_out_beats    <= wdata_lat[15:0];
                    4'h7: begin
                        fsq_poke_reg   <= wdata_lat;
                        fsq_reload_cnt <= fsq_reload_cnt + 32'd1;
                    end
                    default: ;
                endcase
            end else if (S_AXI_BVALID && S_AXI_BREADY) begin
                S_AXI_BVALID <= 1'b0;
            end

            S_AXI_ARREADY <= 1'b0;
            if (S_AXI_ARVALID && !S_AXI_RVALID) begin
                S_AXI_ARREADY <= 1'b1;
                S_AXI_RVALID  <= 1'b1;
                case (S_AXI_ARADDR[5:2])
                    4'h0: S_AXI_RDATA <= PL_SIGNATURE;
                    4'h1: S_AXI_RDATA <= {16'd0, cfg_out_beats};
                    4'h2: S_AXI_RDATA <= {29'd0, (nonzero_tok_cnt != 32'd0), timer_run, done_sticky};
                    4'h3: S_AXI_RDATA <= in_beats_cnt;
                    4'h4: S_AXI_RDATA <= out_beats_cnt;
                    4'h5: S_AXI_RDATA <= active_cycles_cnt;
                    4'h6: S_AXI_RDATA <= stream_crc32_final;
                    4'h7: S_AXI_RDATA <= fsq_poke_reg;
                    4'h8: S_AXI_RDATA <= fsq_reload_cnt;
                    4'h9: S_AXI_RDATA <= nonzero_tok_cnt;
                    default: S_AXI_RDATA <= PL_SIGNATURE;
                endcase
            end else if (S_AXI_RVALID && S_AXI_RREADY) begin
                S_AXI_RVALID <= 1'b0;
            end
        end
    end

    assign pl_led = {(nonzero_tok_cnt != 32'd0), fsq_reload_cnt[0], timer_run, done_sticky};

endmodule

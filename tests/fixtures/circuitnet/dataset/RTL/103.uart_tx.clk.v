// UART transmitter, 8N1
module uart_tx #(parameter CLKS_PER_BIT = 16) (
    input  wire       clk, rst,
    input  wire       start,
    input  wire [7:0] data,
    output reg        tx,
    output wire       busy
);
    localparam IDLE = 2'd0, START = 2'd1, DATA = 2'd2, STOP = 2'd3;
    reg [1:0] state;
    reg [7:0] shreg;
    reg [2:0] bit_idx;
    reg [$clog2(CLKS_PER_BIT)-1:0] tick;
    assign busy = (state != IDLE);
    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE; tx <= 1'b1; tick <= 0; bit_idx <= 0;
        end else begin
            case (state)
                IDLE: if (start) begin shreg <= data; state <= START; tick <= 0; end
                START: begin
                    tx <= 1'b0;
                    if (tick == CLKS_PER_BIT - 1) begin tick <= 0; state <= DATA; end else tick <= tick + 1;
                end
                DATA: begin
                    tx <= shreg[bit_idx];
                    if (tick == CLKS_PER_BIT - 1) begin
                        tick <= 0;
                        if (bit_idx == 3'd7) begin bit_idx <= 0; state <= STOP; end else bit_idx <= bit_idx + 1;
                    end else tick <= tick + 1;
                end
                STOP: begin
                    tx <= 1'b1;
                    if (tick == CLKS_PER_BIT - 1) state <= IDLE; else tick <= tick + 1;
                end
            endcase
        end
    end
endmodule

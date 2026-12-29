// LED blinker written in SystemVerilog (only .sv sources: must not be skipped)
module blink #(parameter int N = 4) (
    input  logic clk,
    input  logic rst,
    output logic led
);
    logic [N-1:0] cnt;
    always_ff @(posedge clk) begin
        if (rst) cnt <= '0;
        else     cnt <= cnt + 1'b1;
    end
    assign led = cnt[N-1];
endmodule

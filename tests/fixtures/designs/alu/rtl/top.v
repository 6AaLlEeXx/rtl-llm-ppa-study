module alu_top (
    input  wire        clk,
    input  wire [2:0]  op,
    input  wire [15:0] a, b,
    output wire [15:0] y,
    output wire        zero
);
    alu u_alu (.clk(clk), .op(op), .a(a), .b(b), .y(y), .zero(zero));
endmodule

// Small ALU with a registered output
module alu (
    input  wire        clk,
    input  wire [2:0]  op,
    input  wire [15:0] a, b,
    output reg  [15:0] y,
    output wire        zero
);
    wire [15:0] sum  = a + b;
    wire [15:0] diff = a - b;
    assign zero = (y == 16'd0);
    always @(posedge clk) begin
        case (op)
            3'd0: y <= sum;
            3'd1: y <= diff;
            3'd2: y <= a & b;
            3'd3: y <= a | b;
            3'd4: y <= a ^ b;
            3'd5: y <= a << b[3:0];
            3'd6: y <= a >> b[3:0];
            default: y <= a * b;
        endcase
    end
endmodule

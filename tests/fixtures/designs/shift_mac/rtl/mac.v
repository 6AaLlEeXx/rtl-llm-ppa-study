// Multiply-accumulate with a pipeline register
module mac (
    input  wire        clk, rst, clear,
    input  wire [7:0]  x, w,
    output reg  [19:0] acc
);
    reg [15:0] prod;
    always @(posedge clk) begin
        prod <= x * w;
        if (rst || clear) acc <= 0;
        else acc <= acc + prod;
    end
endmodule

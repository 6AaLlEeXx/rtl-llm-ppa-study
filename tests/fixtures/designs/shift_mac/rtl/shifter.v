module shifter (
    input  wire        clk,
    input  wire        load,
    input  wire [7:0]  d,
    output wire        q
);
    reg [7:0] r;
    assign q = r[7];
    always @(posedge clk)
        r <= load ? d : {r[6:0], 1'b0};
endmodule

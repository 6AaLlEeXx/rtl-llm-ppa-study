/* Synchronous FIFO, power-of-two depth */
module fifo #(parameter WIDTH = 8, parameter DEPTH_LOG2 = 4) (
    input  wire             clk, rst,
    input  wire             wr_en, rd_en,
    input  wire [WIDTH-1:0] din,
    output wire [WIDTH-1:0] dout,
    output wire             full, empty
);
    reg [WIDTH-1:0] mem [0:(1<<DEPTH_LOG2)-1];
    reg [DEPTH_LOG2:0] wptr, rptr;
    assign full  = (wptr[DEPTH_LOG2] != rptr[DEPTH_LOG2]) && (wptr[DEPTH_LOG2-1:0] == rptr[DEPTH_LOG2-1:0]);
    assign empty = (wptr == rptr);
    assign dout  = mem[rptr[DEPTH_LOG2-1:0]];
    always @(posedge clk) begin
        if (rst) begin
            wptr <= 0;
            rptr <= 0;
        end else begin
            if (wr_en && !full) begin
                mem[wptr[DEPTH_LOG2-1:0]] <= din;
                wptr <= wptr + 1;
            end
            if (rd_en && !empty)
                rptr <= rptr + 1;
        end
    end
endmodule

struct Inputs {
    double opening, g;
    int receiver, H;
};

struct Slot {
    double value;
    int origin, depth;
};

struct WorkEvidence {
    int error, completed, depth, handoff_writes, handoff_reads, reverse_writes;
};

struct Task {
    int row, cell, month;
};

enum { ordinary = 1, producer, consumer, reverse };
enum { numeric_error = 3, depth_error, unfinished_error };

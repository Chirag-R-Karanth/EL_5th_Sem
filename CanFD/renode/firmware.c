#include <stdbool.h>
#include <stdint.h>

#define REG32(address) (*(volatile uint32_t *)(address))
#define CAN1(offset) REG32(0x40006400u + (offset))
#define USART3(offset) REG32(0x40004800u + (offset))
#define RCC_APB1ENR REG32(0x40023840u)

enum {
    REQUEST = 0x101,
    REPLY = 0x102,
    EXCHANGES = 5,
    PAYLOAD_BYTES = 8
};

enum {
    MCR = 0x000, MSR = 0x004, TSR = 0x008, RF0R = 0x00C, BTR = 0x01C,
    TI0R = 0x180, TDT0R = 0x184, TDL0R = 0x188, TDH0R = 0x18C,
    RI0R = 0x1B0, RDT0R = 0x1B4, RDL0R = 0x1B8, RDH0R = 0x1BC,
    FMR = 0x200, FM1R = 0x204, FS1R = 0x20C, FFA1R = 0x214,
    FA1R = 0x21C, F0R1 = 0x240, F0R2 = 0x244,
    INRQ = 1u, INAK = 1u, FINIT = 1u, TXRQ = 1u,
    SILM = 1u << 31, RFOM0 = 1u << 5, TME0 = 1u << 26
};

typedef struct {
    uint32_t id;
    uint32_t sequence;
    uint16_t sample;
    uint16_t result;
} Frame;

static void can_init(void)
{
    RCC_APB1ENR |= 1u << 25; // CAN1EN
    CAN1(MCR) = INRQ;
    while (!(CAN1(MSR) & INAK)) {
    }

    // 16 MHz APB1 / (2 * (1 + 13 + 2)) = 500 kbit/s nominal.
    CAN1(BTR) = (1u << 20) | (12u << 16) | 1u | (LOGGER ? SILM : 0);

    // Filter bank 0, 32-bit mask mode, accepts frames into FIFO 0.
    CAN1(FMR) |= FINIT;
    CAN1(FA1R) &= ~1u;
    CAN1(FM1R) &= ~1u;
    CAN1(FS1R) |= 1u;
    CAN1(FFA1R) &= ~1u;
    CAN1(F0R1) = 0;
    CAN1(F0R2) = 0;
    CAN1(FA1R) |= 1u;
    CAN1(FMR) &= ~FINIT;

    CAN1(MCR) = 0;
    while (CAN1(MSR) & INAK) {
    }
}

static void can_send(const Frame *frame)
{
    while (!(CAN1(TSR) & TME0)) {
    }
    CAN1(TDT0R) = PAYLOAD_BYTES;
    CAN1(TDL0R) = frame->sequence;
    CAN1(TDH0R) = ((uint32_t)frame->result << 16) | frame->sample;
    CAN1(TI0R) = (frame->id << 21) | TXRQ;
}

static void can_receive(Frame *frame)
{
    for (;;) {
        if (!(CAN1(RF0R) & 3u)) {
            continue;
        }
        const uint32_t id = CAN1(RI0R);
        const bool valid = !(id & ((1u << 2) | (1u << 1))) // IDE, RTR
                           && (CAN1(RDT0R) & 0xFu) == PAYLOAD_BYTES;
        if (valid) {
            const uint32_t high = CAN1(RDH0R);
            frame->id = id >> 21;
            frame->sequence = CAN1(RDL0R);
            frame->sample = (uint16_t)high;
            frame->result = (uint16_t)(high >> 16);
        }
        CAN1(RF0R) = RFOM0;
        if (valid) {
            return;
        }
    }
}

static void uart_init(void)
{
    RCC_APB1ENR |= 1u << 18; // USART3EN
    USART3(0x08) = 139; // 16 MHz peripheral clock, approximately 115200 baud
    USART3(0x0C) = (1u << 3) | (1u << 13); // TE, UE
}

static void uart_put(char character)
{
    while (!(USART3(0x00) & (1u << 7))) {
    }
    USART3(0x04) = (uint32_t)character;
}

static void uart_write(const char *text)
{
    while (*text) {
        uart_put(*text++);
    }
}

static void uart_hex(uint32_t value, unsigned digits)
{
    static const char hex[] = "0123456789ABCDEF";
    while (digits) {
        uart_put(hex[(value >> (4 * --digits)) & 0xFu]);
    }
}

static void uart_payload_word(uint32_t value, unsigned bytes)
{
    for (unsigned byte = 0; byte < bytes; ++byte) {
        uart_hex(value >> (8 * byte), 2);
    }
}

static void run_logger(void)
{
    uart_write("id,format,length,data_hex\n");
    for (;;) {
        Frame frame;
        can_receive(&frame);
        uart_hex(frame.id, 3);
        uart_write(",CAN,8,");
        uart_payload_word(frame.sequence, 4);
        uart_payload_word(frame.sample, 2);
        uart_payload_word(frame.result, 2);
        uart_put('\n');
    }
}

static void run_responder(void)
{
    for (;;) {
        Frame frame;
        can_receive(&frame);
        if (frame.id == REQUEST) {
            frame.id = REPLY;
            frame.result = frame.sample * 2;
            can_send(&frame);
        }
    }
}

static void run_requester(void)
{
    // Give the other machines several scheduling quanta to initialize.
    for (unsigned i = 0; i < 100000; ++i) {
        __asm__ volatile("nop");
    }
    for (uint32_t sequence = 1; sequence <= EXCHANGES; ++sequence) {
        const uint16_t sample = 100 + sequence;
        const Frame request = {REQUEST, sequence, sample, 0};
        can_send(&request);

        Frame reply;
        do {
            can_receive(&reply);
        } while (reply.id != REPLY || reply.sequence != sequence
                 || reply.sample != sample || reply.result != sample * 2);
    }
    uart_write("PASS: requester verified all 5 replies\n");
}

void reset_handler(void)
{
    can_init();
    uart_init();
    if (LOGGER) {
        run_logger();
    } else if (RESPONDER) {
        run_responder();
    } else {
        run_requester();
    }
    for (;;) {
        __asm__ volatile("wfi");
    }
}

extern uint32_t _stack_top;
__attribute__((section(".vectors"), used))
const uintptr_t vectors[] = {(uintptr_t)&_stack_top, (uintptr_t)reset_handler};

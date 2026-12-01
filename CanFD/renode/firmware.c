#include <stdbool.h>
#include <stdint.h>

#define REG32(address) (*(volatile uint32_t *)(address))
#define MCAN(offset) REG32(0x4000A000u + (offset))
#define MESSAGE_RAM(offset) REG32(0x4000AC00u + (offset))
#define USART3(offset) REG32(0x40004800u + (offset))

enum {
    REQUEST = 0x101,
    REPLY = 0x102,
    EXCHANGES = 5,
    PAYLOAD_WORDS = 3,
    DLC_12_BYTES = 9,
    RX_COUNT = 8,
    ELEMENT_BYTES = 20,
    TX_OFFSET = RX_COUNT * ELEMENT_BYTES
};

enum {
    CCCR = 0x18, GFC = 0x80, RXF0C = 0xA0, RXF0S = 0xA4,
    RXF0A = 0xA8, RXESC = 0xBC, TXBC = 0xC0, TXESC = 0xC8,
    TXBRP = 0xCC, TXBAR = 0xD0,
    INIT = 1u << 0, CCE = 1u << 1, MON = 1u << 5, FDOE = 1u << 8,
    FDF = 1u << 21
};

typedef struct {
    uint32_t id;
    uint32_t data[PAYLOAD_WORDS];
} Frame;

static void can_init(void)
{
    MCAN(CCCR) = INIT;
    while (!(MCAN(CCCR) & INIT)) {
    }
    const uint32_t mode = FDOE | (LOGGER ? MON : 0);
    MCAN(CCCR) = INIT | CCE | mode;

    // Accept non-matching data frames into FIFO 0 and reject remote frames.
    MCAN(GFC) = 3;
    MCAN(RXESC) = 1; // 12-byte FIFO 0 payload capacity
    MCAN(RXF0C) = RX_COUNT << 16;
    if (!LOGGER) {
        MCAN(TXESC) = 1; // 12-byte transmit payload capacity
        MCAN(TXBC) = (1u << 16) | TX_OFFSET;
    }

    MCAN(CCCR) = mode;
    while (MCAN(CCCR) & INIT) {
    }
}

static void can_send(const Frame *frame)
{
    while (MCAN(TXBRP) & 1u) {
    }
    MESSAGE_RAM(TX_OFFSET) = frame->id << 18;
    MESSAGE_RAM(TX_OFFSET + 4) = FDF | (DLC_12_BYTES << 16);
    for (unsigned i = 0; i < PAYLOAD_WORDS; ++i) {
        MESSAGE_RAM(TX_OFFSET + 8 + 4 * i) = frame->data[i];
    }
    MCAN(TXBAR) = 1;
}

static void can_receive(Frame *frame)
{
    for (;;) {
        const uint32_t status = MCAN(RXF0S);
        if (!(status & 0x7Fu)) {
            continue;
        }
        const uint32_t index = (status >> 8) & 0x3Fu;
        const uint32_t offset = index * ELEMENT_BYTES;
        const uint32_t id_word = MESSAGE_RAM(offset);
        const uint32_t control = MESSAGE_RAM(offset + 4);
        const bool valid = !(id_word & ((1u << 30) | (1u << 29)))
                           && (control & FDF)
                           && ((control >> 16) & 0xFu) == DLC_12_BYTES;
        if (valid) {
            frame->id = (id_word >> 18) & 0x7FFu;
            for (unsigned i = 0; i < PAYLOAD_WORDS; ++i) {
                frame->data[i] = MESSAGE_RAM(offset + 8 + 4 * i);
            }
        }
        MCAN(RXF0A) = index;
        if (valid) {
            return;
        }
    }
}

static void uart_init(void)
{
    USART3(0x0C) = 1085; // 125 MHz peripheral clock, approximately 115200 baud
    USART3(0x00) = (1u << 3) | 1u; // TE, UE
}

static void uart_put(char character)
{
    while (!(USART3(0x1C) & (1u << 7))) {
    }
    USART3(0x28) = (uint32_t)character;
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

static void run_logger(void)
{
    uart_write("id,format,length,data_hex\n");
    for (;;) {
        Frame frame;
        can_receive(&frame);
        uart_hex(frame.id, 3);
        uart_write(",FD,12,");
        for (unsigned i = 0; i < PAYLOAD_WORDS; ++i) {
            for (unsigned byte = 0; byte < 4; ++byte) {
                uart_hex(frame.data[i] >> (8 * byte), 2);
            }
        }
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
            frame.data[2] = frame.data[1] * 2;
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
        const uint32_t sample = 100 + sequence;
        const Frame request = {REQUEST, {sequence, sample, 0}};
        can_send(&request);

        Frame reply;
        do {
            can_receive(&reply);
        } while (reply.id != REPLY || reply.data[0] != sequence
                 || reply.data[1] != sample || reply.data[2] != sample * 2);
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

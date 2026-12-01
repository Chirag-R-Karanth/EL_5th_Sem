# Three-node STM32F407VG Classical CAN simulation

Renode runs three STM32F407VG machines with independent Cortex-M4 firmware images. Their bxCAN CAN1 peripherals share one virtual bus. The firmware configures a nominal 500 kbit/s using the 16 MHz reset clock.

| Node | Role |
| --- | --- |
| Requester | Sends five samples on standard ID `0x101`. Checks each reply before sending the next sample. |
| Responder | Receives each request and sends the original sequence and sample plus the doubled sample on standard ID `0x102`. |
| Logger | Uses bxCAN silent mode and logs both directions through USART3. Its firmware never transmits CAN frames. |

Each Classical CAN frame carries 8 bytes. The little-endian payload contains a 32-bit sequence number, a 16-bit sample, and a 16-bit result, in that order. The result field is zero in a request. The test sends samples 101 through 105.

## Run

Install Renode 1.17.1, GNU Make, the Arm GNU Toolchain (`arm-none-eabi-gcc` and binutils), and Python 3. The firmware is freestanding and builds without a C library.

From the repository root:

```sh
cd CanFD/renode
make test
```

Use `RENODE=/path/to/renode` or `CROSS_COMPILE=/path/to/arm-none-eabi-` as Make arguments if you installed the tools outside your PATH. Use `make run` to create the UART captures without running the verifier.

The simulation runs for 20 ms of virtual time. The logger writes `build/results.csv` with the hexadecimal standard ID, frame format, length in bytes, and payload bytes in transmission order. The first exchange looks like this:

```csv
id,format,length,data_hex
101,CAN,8,0100000065000000
102,CAN,8,010000006500CA00
```

The requester writes `build/requester.log` after validating the fifth reply. The verifier checks that confirmation and every field in the ten expected CSV rows.

The project verifies the exchange and capture at the frame level. Physical bus timing, arbitration, ACK behavior, wiring, and transceivers are outside the scope of this Renode run. The firmware targets the simulated platform.

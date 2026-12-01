# Three-node STM32 CAN-FD simulation

Renode runs three STM32H753 machines with independent firmware images. Their FDCAN1 peripherals share one virtual CAN bus.

| Node | Role |
| --- | --- |
| Requester | Sends five samples on standard ID `0x101`. Checks each reply before sending the next sample. |
| Responder | Receives each request and sends the original sequence and sample plus the doubled sample on standard ID `0x102`. |
| Logger | Uses FDCAN bus-monitor mode and logs both directions through USART3. Its firmware never transmits CAN frames. |

Each CAN-FD frame carries 12 bytes without bit-rate switching. The payload consists of three little-endian unsigned 32-bit values. In order, they are the sequence number, the sample, and the result. The result field is zero in a request. The test sends samples 101 through 105.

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
101,FD,12,010000006500000000000000
102,FD,12,0100000065000000CA000000
```

The requester writes `build/requester.log` after validating the fifth reply. The verifier checks that confirmation and every field in the ten expected CSV rows.

The project verifies the exchange and capture at the frame level. Physical bus timing, arbitration, ACK behavior, wiring, and transceivers are outside the scope of this Renode run. The firmware targets the simulated platform.

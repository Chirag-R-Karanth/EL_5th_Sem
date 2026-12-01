CROSS_COMPILE ?= arm-none-eabi-
RENODE ?= renode
PYTHON ?= python3
CC = $(CROSS_COMPILE)gcc
CFLAGS = -mcpu=cortex-m7 -mthumb -std=c11 -Os -Wall -Wextra -Werror -ffreestanding \
         -ffunction-sections -fdata-sections
LDFLAGS = -nostdlib -Wl,--gc-sections,--build-id=none -T firmware.ld
FIRMWARE = build/requester.elf build/responder.elf build/logger.elf

.PHONY: all run test clean

all: $(FIRMWARE)

build:
	mkdir -p $@

build/requester.elf: LOGGER = 0
build/requester.elf: RESPONDER = 0
build/responder.elf: LOGGER = 0
build/responder.elf: RESPONDER = 1
build/logger.elf: LOGGER = 1
build/logger.elf: RESPONDER = 0

$(FIRMWARE): firmware.c firmware.ld Makefile | build
	$(CC) $(CFLAGS) -DLOGGER=$(LOGGER) -DRESPONDER=$(RESPONDER) $(LDFLAGS) $< -o $@

run: all
	rm -f build/results.csv build/requester.log
	$(RENODE) --disable-gui --plain --console network.resc \
	    -e 'emulation RunFor "0.02"; quit' </dev/null

test: run
	$(PYTHON) verify.py

clean:
	rm -rf build

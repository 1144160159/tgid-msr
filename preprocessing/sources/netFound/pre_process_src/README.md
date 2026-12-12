# Packet preprocessing and intermediate format

The release entry point [capture_embeddings.py](../../../capture_embeddings.py) filters PCAP traffic, splits bidirectional flows, extracts headers and tokenizes encoder inputs. Build the retained C++ tools using [these instructions](packets_processing_src/README.md). The intermediate binary format is documented below.

### File structure
Resulting folder structure:
- <pcap_filename>(folder)
  - <pcap_filename>.pcap.<protocol_number(1,6,17)>
  - <pcap_filename>.pcap.<protocol_number(1,6,17)>
  - ...

### File structure and fields

Each file is a binary stream of packets in a custom format.
First byte is always a procotol number: 1 for ICMP, 6 for TCP, 17 for UDP.
Then, each packet is represented by a sequence of fields without separators.

So, the packet with TCP protocol will have the following structure:
- uint8_t: protocol number
- packet0 representation
- packet1 representation
- ...

#### ICMP packet structure
- uint64_t: unix timestamp with nanoseconds
- uint8_t: IP header length (in bytes)
- uint8_t: Type of Service
- uint16_t: Total Length
- uint8_t: IP Flags
- uint8_t: TTL
- uint32_t: Source IP (as an integer)
- uint32_t: Destination IP (as an integer)
- uint8_t: ICMP type
- uint8_t: ICMP code
- 12 bytes of data padded with zeros

#### TCP packet structure
- uint64_t: unix timestamp with nanoseconds
- uint8_t: IP header length (in bytes)
- uint8_t: Type of Service
- uint16_t: Total Length
- uint8_t: IP Flags
- uint8_t: TTL
- uint32_t: Source IP (as an integer)
- uint32_t: Destination IP (as an integer)
- uint16_t: Source Port
- uint16_t: Destination Port
- uint8_t: TCP flags
- uint16_t: TCP Window Size
- uint32_t: Relative Sequence Number
- uint32_t: Relative Acknowledgement Number
- uint16_t: TCP urgent pointer
- 12 bytes of data padded with zeros

#### UDP packet structure
- uint64_t: unix timestamp with nanoseconds
- uint8_t: IP header length (in bytes)
- uint8_t: Type of Service
- uint16_t: Total Length
- uint8_t: IP Flags
- uint8_t: TTL
- uint32_t: Source IP (as an integer)
- uint32_t: Destination IP (as an integer)
- uint16_t: Source Port
- uint16_t: Destination Port
- uint16_t: Length
- 12 bytes of data padded with zeros

#!/bin/bash
# Stop the simulator(s) on the given port(s): scripts/stop_sim_port.sh 2040 2050
for p in "$@"; do pkill -f "CarlaUE4[.]exe CarlaUE4 -carla-rpc-port=$p "; done

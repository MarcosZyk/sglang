#!/usr/bin/env bash
# Read the host's real topology; container sysfs may be virtualized by lxcfs.
set -euo pipefail
target=$1
{
 read -r online </sys/devices/system/cpu/online
 read -r active </sys/devices/system/cpu/smt/active
 printf 'system_online\t%s\nsmt_active\t%s\n' "$online" "$active"
 for cpu in {8..39} {48..79} {88..119}; do
  base=/sys/devices/system/cpu/cpu$cpu
  read -r siblings <"$base/topology/thread_siblings_list"
  read -r core <"$base/topology/core_id"
  read -r socket <"$base/topology/physical_package_id"
  die=unknown
  if [ -f "$base/topology/die_id" ]; then read -r die <"$base/topology/die_id"; fi
  printf 'cpu\t%s\t%s\t%s\t%s\t%s\n' "$cpu" "$siblings" "$core" "$socket" "$die"
 done
} >"$target"

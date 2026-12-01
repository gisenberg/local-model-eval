#!/usr/bin/env bash
# Every second, append nvme0n1 read MB/s and read IOPS to the output file.
out=$1; prev=($(awk '$3=="nvme0n1"{print $4, $6}' /proc/diskstats))
echo "ts read_mb_s read_iops" > "$out"
while true; do
  sleep 1
  cur=($(awk '$3=="nvme0n1"{print $4, $6}' /proc/diskstats))
  echo "$(date +%s) $(( (cur[1]-prev[1])*512/1048576 )) $(( cur[0]-prev[0] ))" >> "$out"
  prev=("${cur[@]}")
done

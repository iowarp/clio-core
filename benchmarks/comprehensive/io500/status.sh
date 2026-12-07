#!/bin/bash
# Status lines for the IO500 campaign at $1 (run on a campaign host).
R=$1; cd "$R" || exit 1
cat campaign.log
for d in */; do
  d=${d%/}
  grep -a -h -E 'ERROR|FATAL|Abort' $d/io500.out 2>/dev/null | grep -v INVALID | head -3 | sed "s|^|$d |"
  grep -h -E 'FAILED|POSTFLIGHT|rc=' $d/run.log 2>/dev/null | sed "s|^|$d |"
  # A single slow statfs under load is not a dead mount: report a host only
  # after 3 DOWN samples in the case.
  grep -h 'mnt=DOWN' $d/usage.log 2>/dev/null | awk '{c[$2]++} END {for (h in c) if (c[h] >= 3) print h, c[h]}' | sed "s|^|$d mount DOWN x3+: |"
done
c=$(grep ' start ' campaign.log | tail -1 | awk '{print $3}' | tr : _); grep -q "end ${c/_/:} " campaign.log && c=
f=$c/results/result.txt
if [ -n "$c" ] && [ -f "$f" ]; then
  a=$(( ($(date +%s) - $(stat -c %Y "$f")) / 600 ))
  [ $a -ge 8 ] && echo "STALL? $c no phase finished for $((a*10))+ min"
fi
for h in $(cat hosts.txt); do
  ssh -n -o BatchMode=yes -o ConnectTimeout=5 $h "ps -eo user=,pcpu= | awk -v me=\$USER '\$1!=me && \$1!=\"root\" && \$2>=20 {print \$1}' | sort -u | sed \"s/^/OTHER USER busy on $h: /\""
done

#!/bin/bash
# Kill my leftover daemons, lazily unmount my FUSE mounts, delete my data dirs.
pkill -9 -u "$USER" -f '[c]lio_run|[c]lio_cte_fuse|[c]himaera|[r]edis-server|[p]vfs2|[m]inio|[c]eph-|[d]aos_' 2>/dev/null
grep -E "fuse" /proc/mounts | awk '{print $2}' | while read m; do [ -O "$m" ] && fusermount3 -u -z "$m" 2>/dev/null; done
for d in ssd nvme hdd; do
  if [ -d /mnt/$d/llogan ]; then rm -rf /mnt/$d/llogan 2>/dev/null; [ -e /mnt/$d/llogan ] && echo "$d:LEFTOVER($(du -sh /mnt/$d/llogan|cut -f1))" || echo -n "$d:deleted "; fi
done
echo " avail: $(for d in ssd nvme hdd; do [ -d /mnt/$d ] && printf '%s=%s ' $d $(df -h --output=avail /mnt/$d|tail -1|xargs); done)"

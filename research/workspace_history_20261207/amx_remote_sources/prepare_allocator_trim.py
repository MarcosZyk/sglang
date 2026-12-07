"""A single trim-policy factor at fixed mmap threshold; preserve cliff counterexample."""
from pathlib import Path
R=Path('/workspace/research/kda_system');assert Path('/.dockerenv').exists()
s=(R/'allocator_cliff_worker.py').read_text().replace('allocator_cliff','allocator_trim')
a="mmap_after_free_bytes_delta=released['hblkhd']-b['hblkhd']";assert s.count(a)==1;s=s.replace(a,a+",arena_live_bytes_delta=live['arena']-b['arena'],arena_after_free_bytes_delta=released['arena']-b['arena'],arena_freed_bytes=live['arena']-released['arena'],heap_free_after_free_bytes=released['fordblks']")
(R/'allocator_trim_worker.py').write_text(s)
s=(R/'allocator_cliff_campaign.py').read_text().replace('allocator_cliff','allocator_trim');s=s.replace("['default','retained'] if r%2==0 else ['retained','default']","['retained','no_trim'] if r%2==0 else ['no_trim','retained']")
a="if c['allocator']=='retained':env['MALLOC_MMAP_THRESHOLD_']='1073741824'";assert s.count(a)==1;s=s.replace(a,"env['MALLOC_MMAP_THRESHOLD_']='1073741824'\n   if c['allocator']=='no_trim':env['MALLOC_TRIM_THRESHOLD_']='1073741824'")
a=s.index("scope='Direct glibc");b=s.index("'),indent=2)",a);s=s[:a]+"scope='Both arms use the same fixed MALLOC_MMAP_THRESHOLD_=1073741824; only one arm additionally raises MALLOC_TRIM_THRESHOLD_ from default to1073741824. Same original allocate+zero and original norm equations/data/order, three fresh processes/arm,64 balanced cores. mallinfo2 direct-mmap plus arena live/after-free deltas distinguish heap release from new mappings. Cold/adaptive observations retained; last3 steady repeats. This tests release-policy effects and preserves the earlier failed fixed32MiB-cliff hypothesis.'"+s[b+1:];(R/'allocator_trim_campaign.py').write_text(s)
s=(R/'run_allocator_cliff.sh').read_text().replace('allocator_cliff','allocator_trim').replace('cliff_service','trim_service');(R/'run_allocator_trim.sh').write_text(s)
print('ALLOCATOR TRIM CONTROL PREPARED')

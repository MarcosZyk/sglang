from common import *
a=argparse.ArgumentParser();a.add_argument("stage");args=a.parse_args();P=O/args.stage
before={x["Name"]:x for x in json.loads((P/"containers_before.json").read_text())}
after={x["Name"]:x for x in json.loads((P/"containers_after.json").read_text())}
checks={name:{"same_container":x["Id"]==after[name]["Id"],
              "same_running":x["State"]["Running"]==after[name]["State"]["Running"],
              "same_paused":x["State"]["Paused"]==after[name]["State"]["Paused"],
              "same_image":x["Image"]==after[name]["Image"],
              "same_cpuset":x["HostConfig"]["CpusetCpus"]==after[name]["HostConfig"]["CpusetCpus"]}
        for name,x in before.items()}
complete=all(all(v.values()) for v in checks.values())
write(P/"ENVIRONMENT_RESTORED.json",{"complete":complete,"checks":checks,"utc":utc()})
assert complete,checks
print("SERVICES RESTORED",list(checks),flush=True)

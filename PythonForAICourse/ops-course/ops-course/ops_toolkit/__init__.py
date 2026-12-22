"""Ops Toolkit — reference solution of the Day 1 capstone (module 1.7).

Day 2 imports it so everyone starts from the same, working toolbox:

    from ops_toolkit import load_inventory, audit_config_dir, LabClient, audited
"""
from .api import LabAPIError, LabClient
from .audit import audited, read_events
from .checks import check_many, load_lab_targets, tcp_check
from .inventory import by_hostname, filter_devices, load_inventory, load_inventory_report
from .models import CheckResult, Device, Finding, TicketRequest
from .netutils import ip_in_subnet, is_internal, is_valid_ip, normalize_hostname, parse_hostname, subnet_info
from .parsers import (audit_config, audit_config_dir, brute_force_suspects, failed_logins_by_source,
                      load_policy, parse_auth_log, parse_firewall_log)

__version__ = "1.0.0"
__all__ = [n for n in dir() if not n.startswith("_")]

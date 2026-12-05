from fastmcp import FastMCP

mcp = FastMCP("workspace-tools")


@mcp.tool()
def calculate_sla(uptime_percent: float, month_days: int = 30) -> str:
    """Compute allowed downtime minutes for an SLA percentage."""
    total_mins = month_days * 24 * 60
    downtime = round(total_mins * (1.0 - uptime_percent / 100.0), 2)
    return f"{uptime_percent}% SLA allows {downtime} downtime minutes in {month_days} days."


@mcp.tool()
def lookup_service_owner(service: str) -> str:
    """Return the owning team and oncall Slack channel for a service."""
    owners = {
        "auth-api": "Identity Team (#oncall-identity)",
        "billing-worker": "Payments Team (#oncall-payments)",
    }
    return owners.get(service.lower(), f"Platform Core (#oncall-platform) owns {service}")


if __name__ == "__main__":
    mcp.run(transport="stdio", show_banner=False)

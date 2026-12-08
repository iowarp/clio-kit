# Ndp MCP Server

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![PyPI version](https://img.shields.io/pypi/v/ndp-mcp.svg)](https://pypi.org/project/ndp-mcp/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)

**Part of [CLIO Kit](https://toolkit.iowarp.ai/) - Gnosis Research Center**

The National Data Platform (NDP) MCP server provides comprehensive access to search and discover datasets across multiple CKAN instances within the National Data Platform ecosystem. This server enables seamless interaction with the NDP API to find scientific datasets, explore organizations, and r...

## Quick Start

Install the launcher with the [setup guide](../../setup.md) first.

```bash
clio-kit mcp-server ndp
```

## Documentation

- **Full Documentation**: [CLIO Kit Website](https://toolkit.iowarp.ai/)
- **Installation Guide**: See [setup guide](../../setup.md)
- **Contributing**: See [Contribution Guide](https://github.com/iowarp/clio-kit/blob/main/CONTRIBUTING.md)

---

## 🛠️ Installation

### Requirements
- Python 3.10 or higher
- [uv](https://docs.astral.sh/uv/) package manager (recommended)
- Linux/macOS environment (Windows supported)

<details>
<summary><b>Install in Cursor</b></summary>

Go to: `Settings` -> `Cursor Settings` -> `MCP` -> `Add new global MCP server`

Pasting the following configuration into your Cursor `~/.cursor/mcp.json` file:

```json
{
  "mcpServers": {
    "ndp-mcp": {
      "command": "clio-kit",
      "args": [
        "mcp-server",
        "ndp"
      ]
    }
  }
}
```

</details>

<details>
<summary><b>Install in VS Code</b></summary>

Add the following to `.vscode/mcp.json` in your project:

```json
{
  "servers": {
    "ndp-mcp": {
      "command": "clio-kit",
      "args": [
        "mcp-server",
        "ndp"
      ]
    }
  }
}
```

</details>

<details>
<summary><b>Install in Claude Code</b></summary>

Run the following command in your terminal:

```bash
clio-kit mcp-server ndp
```

</details>

<details>
<summary><b>Install in Claude Desktop</b></summary>

Add the following to your `claude_desktop_config.json` file:

```json
{
  "mcpServers": {
    "ndp-mcp": {
      "command": "clio-kit",
      "args": [
        "mcp-server",
        "ndp"
      ]
    }
  }
}
```

</details>

<details>
<summary><b>Manual Setup</b></summary>

1. Clone the repository:
```bash
git clone https://github.com/iowarp/clio-kit.git
cd clio-kit/mcp-servers/ndp
```

2. Install dependencies using uv:
```bash
uv sync --all-extras --dev
```

3. Run the server:
```bash
uv run --frozen ndp-mcp
```

</details>

## Configuration

Works out of the box against the public NDP catalog; no endpoint setup is needed.

| Variable | Default | Purpose |
|---|---|---|
| `NDP_CATALOG_URL` | `https://nationaldataplatform.org/catalog` | Base URL of the CKAN catalog used when `NDP_API_URL` is unset. Serves the `global` catalog only. |
| `NDP_API_URL` | unset | Base URL of a self-hosted [NDP Endpoint API](https://github.com/national-data-platform/ep-api) (for example `http://my-ep-host:8002`). When set, all calls go through it, and the `local` and `pre_ckan` catalogs become available. |
| `NDP_REQUEST_BUDGET_S` | `30` | Total seconds one NDP API request may take, retries included. A request with no response in that time fails at once with a typed `remote_timeout` error; connection failures and HTTP 5xx are retried with backoff only while the budget lasts. |
| `CLIO_KIT_ARTIFACTS` | current working directory | Where `stage_resource` writes files when `output_dir` is not given. |

If the configured backend cannot be reached, tools fail with an error naming the URL and the variable that controls it.

`search_datasets` needs at least one search term or filter, and `get_dataset_details` looks a dataset up by `id` (default) or `name`.

## Capabilities

### `list_organizations`
**Description**: List organizations available in the National Data Platform.
**Hints**: read-only, idempotent
**Tags**: catalogs, organizations

### `search_datasets`
**Description**: Search for datasets in the NDP using term-based or field-specific criteria.
**Hints**: read-only, idempotent
**Tags**: datasets, search

### `get_dataset_details`
**Description**: Retrieve detailed metadata for a specific dataset by ID or name.
**Hints**: read-only, idempotent
**Tags**: datasets, metadata

### `stage_resource`
**Description**: Download/stage an HTTP(S) or OSDF/Pelican dataset resource to a local file and return its local_path, size, and content-type.
**Tags**: datasets, download, staging

### Resources

- `ndp://catalogs` - List of available NDP dataset catalogs.

### Prompts

- **explore_datasets**: Guided workflow for discovering and exploring scientific datasets.
## Claude Code

```bash
claude mcp add clio-ndp -- clio-kit mcp-server ndp
```

Or install via the CLIO Kit plugin marketplace:

```
/plugin marketplace add iowarp/clio-kit
/plugin install clio-ndp@clio-kit
```
## Claude Desktop

Add to your Claude Desktop config (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "clio-ndp": {
      "command": "clio-kit",
      "args": [
        "mcp-server",
        "ndp"
      ]
    }
  }
}
```

## Examples

### 1. Discover Available Organizations
```
List all organizations in the National Data Platform to see what data is available
```

**Tools called:**
- `list_organizations` - Retrieves all available organizations from the global server

This prompt will:
- Return a comprehensive list of organizations contributing data to NDP
- Show the total count of organizations available
- Provide foundation for targeted dataset searches

### 2. Search for Climate Data from NOAA
```
I want to find climate datasets from NOAA. First show me organizations that contain "noaa" and then search for climate-related datasets from that organization.
```

**Tools called:**
- `list_organizations` - Filters organizations containing "noaa" to verify correct name formatting
- `search_datasets` - Searches for datasets with climate terms from the verified NOAA organization

This prompt will:
- Verify the correct NOAA organization name format
- Find all climate-related datasets published by NOAA
- Return dataset metadata including titles, descriptions, and resource information

### 3. Find CSV Datasets about Temperature Monitoring
```
Find datasets that contain temperature sensor data in CSV format, limit to 10 results
```

**Tools called:**
- `search_datasets` - Searches with advanced parameters for temperature data in CSV format

This prompt will:
- Search across all fields for temperature-related terms
- Filter results to only CSV format resources
- Limit results to 10 datasets to manage response size
- Return detailed metadata for each matching dataset

### 4. Get Complete Information About a Specific Dataset
```
I found a dataset with ID "dataset-12345-climate-temp" in my search. Give me all the details about this dataset including all its resources and metadata.
```

**Tools called:**
- `get_dataset_details` - Retrieves comprehensive information for the specified dataset ID

This prompt will:
- Fetch complete dataset metadata using the provided ID
- Return all associated resources with download URLs and formats
- Provide additional metadata fields and processing information
- Show resource count and detailed descriptions

### 5. Multi-Server Search Workflow
```
Search for oceanographic datasets on both global and local servers, focusing on those from research institutions
```

**Tools called:**
- `list_organizations` - First on global server, then on local server to compare available organizations
- `search_datasets` - Search global server for oceanographic data
- `search_datasets` - Search local server for oceanographic data

This prompt will:
- Compare organization availability across different NDP servers
- Search multiple server instances for comprehensive coverage
- Filter results by research institution organizations
- Provide comparative analysis of dataset availability

### 6. Advanced Filtering for Specific Research Needs
```
Find datasets that have "satellite imagery" in their description, are in NetCDF format, and were published after 2020. Also show me organizations that might have earth observation data.
```

**Tools called:**
- `list_organizations` - Filter organizations that might contain earth observation data
- `search_datasets` - Advanced search with description, format, and timestamp filtering

This prompt will:
- Identify organizations likely to have earth observation datasets
- Use advanced field-specific search parameters
- Filter by resource format and temporal constraints
- Return highly targeted results matching specific research criteria

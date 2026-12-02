# Help System for PreparAtrium GUI

## Overview

The help system provides context-sensitive tooltips and help icons throughout the GUI to explain what each tool does.

## Components

### 1. `HelpIcon` - The Help Button Widget
- Small blue `?` button (24x24 px)
- Shows tooltip on hover
- Located next to or below UI elements

```python
from preparatrium.gui.utils import HelpIcon, get_help_text

help_btn = HelpIcon(get_help_text("widget_name"))
layout.addWidget(help_btn)
```

### 2. `help_texts.py` - Centralized Help Text Database
All help texts are stored in `HELP_TEXTS` dictionary for easy maintenance.

```python
HELP_TEXTS = {
    "btn_play": "Play video sequence",
    "slider_lower": "Set minimum threshold for image display (black level)",
    # ... more texts
}
```

## How to Add Help to a Widget

### Step 1: Add Text to `help_texts.py`
```python
HELP_TEXTS = {
    "your_widget_name": "Clear explanation of what this widget does",
}
```

### Step 2: Add Tooltip to Widget
```python
from preparatrium.gui.utils import get_help_text

self.your_widget.setToolTip(get_help_text("your_widget_name"))
```

### Step 3: Add Help Icon (Optional)
```python
from preparatrium.gui.utils import HelpIcon

layout.addWidget(HelpIcon(get_help_text("your_widget_name")))
```

## Implementation in Loader Panel

Currently integrated in:
- **playback.py** - Display settings and playback controls
  - Sliders: lower/upper thresholds
  - Checkboxes: overlay, scale bar, display speed
  - Buttons: prev, play, pause, next
  - Input: frame number, speed multiplier

## Styling

The HelpIcon has built-in styling:
- Background: Blue (#0066CC)
- Hover: Darker blue (#0052A3)
- Pressed: Even darker (#003D7A)
- Circular shape (border-radius: 12px)

## Extending to Other Modules

To add help icons to other loader components:

1. **Preview.py** - Image display options
2. **File Browser** - File selection help
3. **Filters Panel** - Filter explanation
4. **Advanced Tools** - Advanced processing options
5. **Templates Panel** - Template management

Just follow the same pattern:
1. Add entries to `HELP_TEXTS`
2. Add `.setToolTip()` calls to widgets
3. Add `HelpIcon` widgets to layouts as needed

## Best Practices

1. **Keep texts short** - 1-2 sentences max
2. **Be specific** - Explain what the tool does, not what it doesn't
3. **Use action words** - "Set", "Show", "Toggle", etc.
4. **Target new users** - Assume they don't know the domain
5. **Avoid jargon** - Use plain language

## Example Help Text Patterns

```
Display settings:   "Show/hide [feature]" or "Set [parameter] to [effect]"
Input fields:       "Enter [unit] value for [effect]"
Buttons:            "[Verb] [noun]" (e.g., "Set grayscale median")
Sliders:            "Adjust [parameter] from [min] to [max]"
```

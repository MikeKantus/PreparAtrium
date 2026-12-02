"""Help button widget for matplotlib interfaces."""
import matplotlib.pyplot as plt
from matplotlib.widgets import Button


class HelpButton:
    """Small '?' button for matplotlib figures that shows help text on hover."""
    
    def __init__(self, ax, help_text, size=0.04):
        """
        Create a help button in the given axes.
        
        Args:
            ax: matplotlib axes to place the button in
            help_text: Text to show as tooltip
            size: size of the button (default 0.04)
        """
        self.ax = ax
        self.help_text = help_text
        
        # Create button with '?' label
        self.button = Button(ax, '?', hovercolor='0.9')
        
        # Store the help text for tooltip
        self.button._help_text = help_text
        
        # Connect hover event
        self.button.on_hover(self._on_hover)
        
        # Style the button to match the theme
        self._style_button()
    
    def _style_button(self):
        """Apply styling to match the dark theme."""
        # The button will use default matplotlib styling
        # which can be customized via rcParams if needed
        pass
    
    def _on_hover(self, event):
        """Show help text when hovering over the button."""
        # In matplotlib, we can't easily show tooltips
        # but we can update the figure title or status bar
        if hasattr(self.button, '_help_text'):
            # Show help text in figure title temporarily
            fig = self.ax.figure
            original_title = fig._suptitle.get_text() if hasattr(fig, '_suptitle') else ""
            fig.suptitle(self.button._help_text, fontsize=8, color='white')
            fig.canvas.draw_idle()
            # Restore original title after delay - this would need more complex handling
    
    @staticmethod
    def create_in_axes(parent_ax, position, help_text, size=0.04):
        """
        Create a help button in a new axes at the specified position.
        
        Args:
            parent_ax: parent axes to create the button axes in
            position: [x, y, width, height] position for the button axes
            help_text: help text to display
            size: size of the button
            
        Returns:
            HelpButton instance
        """
        fig = parent_ax.figure
        help_ax = fig.add_axes(position)
        help_ax.set_axis_off()
        return HelpButton(help_ax, help_text, size)

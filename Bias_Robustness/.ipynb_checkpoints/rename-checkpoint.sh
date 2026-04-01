#!/bin/bash

# Path to the target folder
TARGET_DIR="/ptmp/qinwang/notebooks/Lattice_and_Graph/Bias_RobustnessNNNN_Square_Lattice"

# Function to fix filenames for a given prefix
fix_filenames() {
    local prefix=$1
    for file in "$TARGET_DIR"/"$prefix"_amp=*; do
        # Skip if no files match
        [[ -e "$file" ]] || continue

        # Extract the float number part (handles long floats and shorter ones)
        float=$(echo "$file" | sed -E "s/.*${prefix}_amp=([0-9]+\.[0-9]+).*/\1/")

        # Check if float extraction worked
        if [[ $float =~ ^[0-9]+\.[0-9]+$ ]]; then
            # Round the float to two decimal places
            rounded=$(printf "%.2f" "$float")

            # Construct the new filename
            new_name="$TARGET_DIR/${prefix}_amp=$rounded"

            # Rename only if the name changes
            if [[ "$file" != "$new_name" ]]; then
                mv "$file" "$new_name"
                echo "Renamed: $file -> $new_name"
            fi
        fi
    done
}

# Fix filenames for both "ye" and "yp"
fix_filenames "ye"
fix_filenames "yp"

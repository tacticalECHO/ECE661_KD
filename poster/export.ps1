# Export poster/poster.pptx to PDF and a PNG preview with PowerPoint.
param([string]$Pptx = "$PSScriptRoot\poster.pptx")
$pdf = [IO.Path]::ChangeExtension($Pptx, ".pdf")
$png = [IO.Path]::ChangeExtension($Pptx, ".png")
$app = New-Object -ComObject PowerPoint.Application
try {
    $deck = $app.Presentations.Open($Pptx, $true, $false, $false)
    $deck.SaveAs($pdf, 32)  # ppSaveAsPDF
    $deck.Slides(1).Export($png, "PNG", 4000, 2250)
    $deck.Close()
} finally {
    $app.Quit()
}
"Saved $pdf"
"Saved $png"
